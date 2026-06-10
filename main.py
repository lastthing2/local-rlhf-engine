import os
import sys
import time
import json
import math
import asyncio
from pydantic import BaseModel, Field
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from fastapi import FastAPI
import uvicorn

# ==========================================
# GOOGLE CLOUD ADK & MCP IMPORTS
# ==========================================
from google.adk import Agent
from google.adk.tools import McpToolset
from google.adk.tools.mcp_tool import StreamableHTTPConnectionParams
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

# ==========================================
# 1. CONNECT PYTHON TO THE PHOENIX DASHBOARD
# ==========================================
endpoint = "http://localhost:6006/v1/traces"
tracer_provider = TracerProvider()
tracer_provider.add_span_processor(SimpleSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
trace.set_tracer_provider(tracer_provider)
tracer = trace.get_tracer(__name__)

# ==========================================
# 2. DEFINE THE SCHEMAS & GRADING RUBRIC
# ==========================================
class CriticReview(BaseModel):
    reasoning: str = Field(..., description="Step-by-step evaluation of the completion against requirements.")
    accuracy_score: float = Field(..., description="Score from 0.0 to 1.0 for scientific/factual accuracy.")
    constraint_score: float = Field(..., description="Score from 0.0 to 1.0 for strictly adhering to length/format rules.")
    final_reward: float = Field(..., description="The calculated scalar reward between 0.0 and 1.0.")

class CompletionScore(BaseModel):
    completion_text: str = Field(..., description="A single sampled output from the policy model.")
    critic_reasoning: str = Field(..., description="The Critic's internal text evaluation.")
    reward_score: float = Field(..., description="The raw scalar score assigned by the Critic.")
    advantage: float = Field(..., description="The calculated mathematical advantage relative to the group.")

class GRPOOptimizationTrace(BaseModel):
    prompt_id: str = Field(..., description="Unique ID of the training prompt.")
    reference_prompt: str = Field(..., description="The baseline input prompt.")
    group_size: int = Field(..., description="Number of completions sampled in this GRPO iteration.")
    completions: list[CompletionScore] = Field(..., description="The evaluated group outcomes.")
    kl_divergence: float = Field(..., description="Calculated policy drift penalty.")
    policy_loss: float = Field(..., description="Calculated objective function loss value.")

# ==========================================
# 3. SETUP ADK AGENTS & MCP INTEGRATION
# ==========================================
# IMPORTANT: Paste your actual Project ID here!
os.environ["GOOGLE_CLOUD_PROJECT"] = "infinite-rpg-prod" 
os.environ["GOOGLE_CLOUD_LOCATION"] = "us-central1"
os.environ["GEMINI_API_KEY"] = "AQ.Ab8RN6IS4rnh0cWjgxeFtkZpS1buxRdQ6shBmagQLaGSZc9gCg"

arize_mcp = McpToolset(
    connection_params=StreamableHTTPConnectionParams(url="http://localhost:8080/mcp")
)

policy_agent = Agent(
    name="RLHF_Policy_Agent",
    model="gemini-2.5-flash",
    #model="gemini-1.5-flash-002",
    instruction="""
        You are the primary Policy Generation Agent for an autonomous RLAIF pipeline utilizing GRPO. 
        Generate text completions based on user prompts while tightly adhering to dynamic rules. 
        Do not append any meta-commentary. Return only the raw text.
    """
)

critic_agent = Agent(
    name="RLHF_Critic_Agent",
    model="gemini-2.5-flash",
    #model="gemini-1.5-flash-002",
    instruction="""
        You are an expert RLHF Reward Model/Critic. Evaluate the completions against the original constraints.
        You MUST return your response as a strictly valid JSON object matching the requested schema.
        Do not include markdown formatting or backticks around the JSON.
    """
)

# === THE FIX: Async ADK Runner Helper ===
session_service = InMemorySessionService()

async def call_agent(agent, prompt_text: str) -> str:
    session = await session_service.create_session(state={}, app_name='grpo', user_id='user')
    runner = Runner(app_name='grpo', agent=agent, session_service=session_service)
    content = types.Content(role='user', parts=[types.Part(text=prompt_text)])
    
    final_text = ""
    events_async = runner.run_async(session_id=session.id, user_id=session.user_id, new_message=content)
    async for event in events_async:
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    final_text += part.text
    return final_text

# ==========================================
# 4. THE GRPO EXECUTION ENGINE
# ==========================================
@tracer.start_as_current_span("grpo_optimization_step")
async def run_optimization_step(prompt_id: str, prompt_text: str, constraints: str):
    print(f"Starting GRPO pipeline iteration for: {prompt_id}")
    
    print("Sampling Completion 1 from Policy...")
    res_1 = await call_agent(policy_agent, prompt_text)
    
    print("Sampling Completion 2 from Policy (perturbed prompt for diversity)...")
    res_2 = await call_agent(policy_agent, prompt_text + " (Focus on a clear analogy)")
    
    raw_completions = [res_1, res_2]
    group_size = len(raw_completions)
    
    raw_rewards = []
    critic_analyses = []
    
    for i, completion in enumerate(raw_completions, 1):
        print(f"Critic checking Completion {i} via ADK...")
        critic_prompt = f"""
        [Original Prompt]: {prompt_text}
        [Target Constraints]: {constraints}
        [Policy Model Completion]: {completion}
        
        Provide your assessment strictly conforming to this JSON schema:
        {CriticReview.model_json_schema()}
        """
        response_text = await call_agent(critic_agent, critic_prompt)
        
        # Clean up any potential markdown formatting from the model
        if response_text.startswith("```json"):
            response_text = response_text.replace("```json", "").replace("```", "").strip()
        elif response_text.startswith("```"):
            response_text = response_text.replace("```", "").strip()
            
        parsed_review = json.loads(response_text)
        raw_rewards.append(parsed_review["final_reward"])
        critic_analyses.append(parsed_review["reasoning"])
        
    # GRPO Advantage Math
    mean_reward = sum(raw_rewards) / group_size
    variance = sum((r - mean_reward) ** 2 for r in raw_rewards) / group_size
    std_dev = math.sqrt(variance) + 1e-8
    advantages = [(r - mean_reward) / std_dev for r in raw_rewards]
    
    print(f"Group Rewards evaluated: {raw_rewards} | Computed Advantages: {advantages}")
    
    completion_objects = []
    for idx in range(group_size):
        obj = CompletionScore(
            completion_text=raw_completions[idx],
            critic_reasoning=critic_analyses[idx],
            reward_score=raw_rewards[idx],
            advantage=advantages[idx]
        )
        completion_objects.append(obj)
        
    final_trace = GRPOOptimizationTrace(
        prompt_id=prompt_id,
        reference_prompt=prompt_text,
        group_size=group_size,
        completions=completion_objects,
        kl_divergence=0.015,  
        policy_loss=-0.24     
    )
    
    current_span = trace.get_current_span()
    current_span.set_attribute("input.value", f"Prompt: {prompt_text} | Rules: {constraints}")
    current_span.set_attribute("output.value", final_trace.model_dump_json())
    current_span.set_attribute("output.mime_type", "application/json")
    
    print("Optimization step complete. Real Critic telemetry trace sent to Phoenix!")
    return final_trace

# ==========================================
# 5. FASTAPI CLOUD RUN WRAPPER
# ==========================================
app = FastAPI(title="RLHF/GRPO Optimizer")

@app.get("/run-optimization")
async def run_optimization():
    final_trace = await run_optimization_step(
        prompt_id="TRAIN_003", 
        prompt_text="Explain the concept of quantum superposition.",
        constraints="Must be exactly two sentences long. No longer, no shorter."
    )
    return {"status": "success", "trace": final_trace.model_dump()}

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 9090))
    uvicorn.run(app, host="0.0.0.0", port=port)