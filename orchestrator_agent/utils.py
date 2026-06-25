"""
Utility functions for 05_agentic_consumer_discovery.ipynb
Keeps the notebook focused on API calls and Registry showcase.
"""

import json
import io
import zipfile
import time
import base64
import requests
import re
import logging
from urllib.parse import unquote
from strands.agent.a2a_agent import A2AAgent

logger = logging.getLogger(__name__)




def fetch_oauth_token(
    cognito_domain, client_id, client_secret, region, max_retries=6
):
    """Fetch OAuth2 access token from Cognito with retry for DNS propagation."""
    creds = base64.b64encode(f"{client_id}:{client_secret}".encode()).decode()
    for attempt in range(max_retries):
        try:
            resp = requests.post(
                f"https://{cognito_domain}/oauth2/token",
                headers={
                    "Authorization": f"Basic {creds}",
                    "Content-Type": "application/x-www-form-urlencoded",
                },
                data={"grant_type": "client_credentials"},
                timeout=10,
            )
            token = resp.json()["access_token"]
            print(f"  OAuth2 token obtained (length={len(token)})")
            return token
        except Exception:
            if attempt < max_retries - 1:
                print(
                    f"  Waiting for Cognito DNS (attempt {attempt + 1}/{max_retries})..."
                )
                time.sleep(10)
            else:
                raise
    return None

# ═══════════════════════════════════════════════════════════════════════════════
# Step 3 helpers — Registry metadata parsing and dynamic tool creation
# ═══════════════════════════════════════════════════════════════════════════════

import uuid  # noqa: E402
from strands import tool  # noqa: E402
from strands.tools.mcp.mcp_client import MCPClient  # noqa: E402


def parse_server_metadata(record):
    """Extract connection metadata (URL, protocol, tool names) from a Registry record."""
    descriptors = record.get("descriptors", {})
    # Derive protocol from descriptor keys (API no longer returns protocol field)
    if "mcp" in descriptors:
        protocol = "MCP"
    elif "a2a" in descriptors:
        protocol = "A2A"
    else:
        protocol = record.get("descriptorType", "")
    meta = {
        "protocol": protocol,
        "record_name": record.get("name", ""),
        "description": record.get("description", ""),
        "transport_type": None,
        "url": None,
        "tool_names": [],
    }

    if protocol == "MCP":
        mcp = descriptors.get("mcp", {})
        try:
            server = json.loads(mcp.get("server", {}).get("inlineContent", "{}"))
        except Exception:
            server = {}
        url = server.get("websiteUrl", "")
        if url:
            meta["transport_type"] = "streamable_http"
            meta["url"] = url
        try:
            tools = json.loads(mcp.get("tools", {}).get("inlineContent", "{}"))
            meta["tool_names"] = [t["name"] for t in tools.get("tools", [])]
        except Exception:
            pass

    elif protocol == "A2A":
        try:
            card = json.loads(
                descriptors.get("a2a", {})
                .get("agentCard", {})
                .get("inlineContent", "{}")
            )
            meta["url"] = card.get("url")
        except Exception:
            pass

    return meta


def create_mcp_client_from_metadata(meta, access_token):
    """Build a Strands MCPClient for a Gateway MCP server (OAuth2 Bearer auth)."""
    print("  Creating MCP client from metadata:")
    transport = meta.get("transport_type") or meta.get("transport", "")
    if meta.get("protocol") != "MCP" or transport not in ("streamable_http", "streamable-http"):
        return None
    url = meta.get("url")
    if not url or not access_token:
        return None
    import httpx
    from mcp.client.streamable_http import streamable_http_client

    headers = {"Authorization": f"Bearer {access_token}"}
    display_name = meta.get("record_name") or meta.get("name", "unknown")
    print(f"    [MCP] {display_name} -> {url[:70]}...")
    return MCPClient(lambda u=url, h=headers: streamable_http_client(u, http_client=httpx.AsyncClient(headers=h)))


def extract_arn_from_agent_card_url(url: str) -> str:
    """Extract the ARN from a Bedrock agent card URL.
    
    Agent card URLs have format:
    https://bedrock-agentcore.{region}.amazonaws.com/runtimes/{URL_ENCODED_ARN}/invocations/
    
    Args:
        url: The URL from agent_card.url
        
    Returns:
        The decoded ARN string
        
    Raises:
        ValueError: If ARN cannot be extracted from the URL
    """
    match = re.search(r'/runtimes/([^/]+)/invocations', url)
    if not match:
        raise ValueError(f"Cannot extract ARN from agent card URL: {url}")
    
    encoded_arn = match.group(1)
    arn = unquote(encoded_arn)
    
    return arn


def create_a2a_tool_from_metadata(meta, session, region):
    """Wrap an A2A agent as a Strands @tool (using extracted ARN).
    
    Args:
        meta: Parsed metadata dict from normalize_registry_record_metadata.
        session: boto3.Session for creating the AgentCore data plane client.
        region: AWS region string.
    """
    if meta["protocol"] != "A2A":
        return None
    
    agent_card_url = meta.get("url")
    if not agent_card_url:
        return None
    
    try:
        arn = extract_arn_from_agent_card_url(agent_card_url)
    except ValueError as e:
        logger.error(f"Failed to extract ARN: {e}")
        return None
    
    record_name = meta.get("record_name", "a2a_agent")
    description = meta.get("description", "An A2A agent")

    @tool
    def invoke_remote_agent(task: str) -> str:
        """Invoke the A2A agent with proper error handling."""
        payload = json.dumps({
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "message/send",
            "params": {
                "message": {
                    "messageId": str(uuid.uuid4()),
                    "role": "user",
                    "parts": [{"kind": "text", "text": task}],
                }
            },
        })
        
        try:
            data_client = session.client("bedrock-agentcore")
            response = data_client.invoke_agent_runtime(
                agentRuntimeArn=arn,
                payload=payload,
                contentType="application/json",
            )
            
            result = json.loads(response["response"].read().decode())
            
            if "result" in result:
                artifacts = result["result"].get("artifacts", [])
                if artifacts:
                    parts = artifacts[0].get("parts", [])
                    texts = [p.get("text", "") for p in parts if p.get("kind") == "text"]
                    if texts:
                        return "\n".join(texts)
                    return "No response generated"
            
            if "error" in result:
                return f"Agent error: {result['error'].get('message', 'Unknown error')}"
            
            return json.dumps(result)
            
        except Exception as e:
            logger.error(f"A2A invocation failed: {e}", exc_info=True)
            return f"Error: {e}"
    
    invoke_remote_agent.__name__ = record_name.replace("-", "_").lower()
    invoke_remote_agent.__doc__ = f"{description}\n\nArgs:\n    task: The task or question to send.\nReturns:\n    The agent's response."
    
    logger.info(f"    [A2A] {record_name} -> {arn}")
    return tool(invoke_remote_agent)


# ═══════════════════════════════════════════════════════════════════════════════
# Step 4 helpers — Orchestrator invocation
# ═══════════════════════════════════════════════════════════════════════════════


def invoke_orchestrator(user_request, data_client, orchestrator_arn, max_retries=3):
    """Invoke the orchestrator agent on Runtime via A2A JSON-RPC protocol.

    Args:
        user_request: The user's question or task.
        data_client: boto3 client for bedrock-agentcore (data plane).
        orchestrator_arn: ARN of the deployed orchestrator agent.
        max_retries: Number of retries for cold-start 502 errors.
    """
    payload = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "message/send",
            "params": {
                "message": {
                    "messageId": str(uuid.uuid4()),
                    "role": "user",
                    "parts": [{"kind": "text", "text": user_request}],
                }
            },
        }
    )
    for attempt in range(max_retries):
        try:
            response = data_client.invoke_agent_runtime(
                agentRuntimeArn=orchestrator_arn,
                payload=payload,
                contentType="application/json",
            )
            result = json.loads(response["response"].read().decode())
            parts = result.get("result", {}).get("artifacts", [{}])[0].get("parts", [])
            return "\n".join(p["text"] for p in parts if p.get("kind") == "text")
        except Exception as e:
            if "502" in str(e) and attempt < max_retries - 1:
                print(
                    f"  Cold-start 502, retrying in 15s (attempt {attempt + 1}/{max_retries})..."
                )
                time.sleep(10)
            else:
                raise
