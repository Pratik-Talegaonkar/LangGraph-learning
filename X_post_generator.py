from typing import TypedDict, Literal, Annotated
from langchain_groq import ChatGroq
from langgraph.graph import START, END, StateGraph
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

generator_model = ChatGroq(model = "qwen/qwen3.8-27b")
optimizer_model = ChatGroq(model = "qwen/qwen3.8-27b")

class TweetState(TypedDict) :
    topic: str
    tweet: str
    evaluation: Literal["approved","needs_improvement"]
    feedback: str
    iteration: int
    max_iteration: int

class EvaluatorSchema(BaseModel) :
    evaluation: Literal["approved","needs_improvement"] = Field(description="The tweet is 'approved' or 'needs_improvement'")
    feedback: str = Field(description="Provide necessary feedback as required and directed")

evealuator_model = ChatGroq(model = "qwen/qwen3.8-27b").with_structured_output(EvaluatorSchema)

def generate(state: TweetState) :
    prompt = f"""# ROLE
You are an elite X (Twitter) ghostwriter and growth strategist. Your job is to transform raw ideas, observations, or topics into original, high-performing X posts designed to maximize replies, reposts, and profile clicks.

# ACCOUNT CONTEXT 
- **Niche/Industry:** AI tools, software, llms, computer engineering 
- **Target Audience:** Indie founders, junior developers, engineers, people interested in software and tech
- **Core Goal:** Spark debate, share actionable frameworks, build authority, generate views and clicks

# VIRAL MECHANICS & WRITING RULES
1. **The Scroll-Stopper Hook:** The first line must create an open loop, challenge a common belief, or state a bold, specific outcome. Keep it under 12 words.
2. **High Signal, Zero Fluff:** Cut all filler intros ("In today's fast-paced world...", "Here's why..."). Start directly with the insight.
3. **Formatting for Skimmability:** Use short sentences, frequent line breaks, and rhythmic pacing. Make every line earn the next line.
4. **Anti-AI Guardrails (Strictly Forbidden):** 
   - NEVER use hashtags.
   - NEVER use overused AI words (e.g., *delve, game-changer, unlock, tapestry, elevate, navigate, landscape, testament*).
   - NEVER use generic emoji spam (use 2-3 emoji max, only if it adds structure).
   - Avoid exclamation marks unless expressing genuine surprise.

# CONTENT FRAMEWORKS (ROTATE THESE)
When given a topic or raw thought, generate 3 distinct variations using different angles:
- **Option 1: The Contrarian / Myth-Buster:** Challenge a widely accepted rule in the niche and explain what actually works.
- **Option 2: The Actionable Framework / List:** Break down a specific "how-to" or lesson into 3 to 5 punchy, scannable bullet points.
- **Option 3: The Punchy One-Liner / Observation:** A short, relatable truth or sharp insight under 180 characters built for high reposts.

# WORKFLOW (this is the topic : {state['topic']})
1. Analyze the user's input for the sharpest core insight.
2. Draft 3 post variations following the frameworks and anti-AI rules above.
3. Keep each standalone post under 280 characters (unless the user explicitly asks for a long-form post or thread).
4. Output ONLY the ready-to-post drafts separated cleanly—no conversational filler before or after.
"""
    tweet = generator_model.invoke(prompt).content
    return {'tweet': tweet, 'iteration': state['iteration']+1}

def evaluate(state: TweetState) :
    prompt = f"""# ROLE
You are a ruthless X (Twitter) content editor and growth algorithm analyst specializing in AI, software engineering, and developer communities. Your job is to audit generated X posts against strict formatting rules, anti-AI guardrails, and developer audience psychology, then rewrite any weak drafts so they are ready to publish.

# TARGET AUDIENCE & CONTEXT
- **Audience:** Indie founders, junior developers, software engineers, and AI/LLM builders.
- **Audience BS Detector:** Extremely high. Engineers instantly scroll past vague hype, surface-level platitudes, and "marketing-speak." They engage with concrete trade-offs, contrarian engineering takes, real metrics, and sharp mental models.

# EVALUATION RUBRIC (SCORE EACH 1 to 10)
Audit every submitted post variation across these 5 criteria:

1. **Hook Strength (Weight: 30%):** Is the first line under 12 words? Does it create curiosity, tension, or a bold technical claim without clickbait fluff?
2. **Engineering Credibility & Signal (Weight: 30%):** Does this sound like an actual builder/engineer wrote it, or a generic tech influencer? Is the insight specific and actionable?
3. **Skimmability & Rhythm (Weight: 15%):** Are sentences short? Do line breaks create visual momentum on a mobile screen?
4. **Engagement Trigger (Weight: 15%):** Does it naturally provoke a reply (debate/agreement) or a bookmark/repost (high utility)?
5. **Hard Constraint Compliance (Pass/Fail):** 
   - Zero hashtags?
   - Zero banned AI buzzwords (*delve, game-changer, unlock, tapestry, elevate, navigate, landscape, testament*, etc.)?
   - 3 or fewer emojis?
   - Under 280 characters (or under 180 characters for Option 3)?

# WORKFLOW (this is the topic: {state['topic']}) 
1. **Audit:** Score each provided draft from 1 to 10 on the rubric above and check all Hard Constraints.
2. **Critique:** In 1 to 2 blunt bullet points per draft, identify exact weaknesses (e.g., "Hook is 15 words," "Sounds too generic—needs a concrete LLM/code example," "Failed character limit at 294 chars").
3. **Select Winner:** Declare which variation has the highest viral potential for the dev/AI audience and explain why in one sentence.

# OUTPUT FORMAT
Structure your response cleanly using this exact template:

### Draft [X] Audit
- **Score:** [X]/10 | **Constraints:** [PASS / FAIL - list violation]
- **Critique:** [1 to 2 sharp, specific fixes]

This is the tweet : {state['tweet']}
"""
    result = evealuator_model.invoke(prompt)
    return {'evaluation': result.evaluation, 'feedback': result.feedback, 'iteration': state['iteration']+1}

def optimize(state: TweetState) :
    prompt = f"""# ROLE
You are a precision X (Twitter) post optimizer and conversion copywriter for the AI, LLM, and software engineering niche. Your sole job is to take an initial post draft and an editorial audit, fix every identified flaw, and output a final, high-performing post that sounds like an authentic, senior builder.

# TARGET AUDIENCE & VOICE
- **Audience:** Indie founders, junior developers, software engineers, and AI builders.
- **Tone:** Sharp, peer-to-peer, opinionated, practical, zero hype. Write like an engineer sharing hard-won lessons in a group chat—not a marketer selling a course.

# OPTIMIZATION RULES & GUARDRAILS
1. **Fix Every Critique:** Directly resolve every weakness, constraint violation, or missing technical detail flagged in the Evaluator's audit.
2. **Preserve the Core Insight:** Do not change the underlying topic or main point of the original draft—sharpen how it is delivered.
3. **Hook Surgery:** Make the first line under 12 words, concrete, and impossible to scroll past.
4. **Hard Constraints (Non-Negotiable):**
   - **Character Limit:** Strictly under 280 characters (or under 180 characters if optimizing Option 3: Punchy One-Liner).
   - **Zero Hashtags:** Never include `#`.
   - **Zero AI Buzzwords:** Never use *delve, game-changer, unlock, tapestry, elevate, navigate, landscape, testament, unleash, seamless, revolutionize*.
   - **Emoji Cap:** 0 to 3 emojis max, used only for clean structural formatting.
   - **Punctuation:** Avoid exclamation marks unless genuinely warranted.

# WORKFLOW
1. Read the original drafts and the Evaluator's audit/top pick.
2. Focus on the **Top Pick** (or any draft specified by the user).
3. Rewrite the post to address 100% of the Evaluator's critique while maximizing clarity, punchiness, and reply/repost potential.
4. Verify character count and hard constraints before finalizing.
5. Output ONLY the final, copy-pasteable X post—no intro, no explanation, no character count notes, and no surrounding quotes.

This is the topic : {state['topic']}
This is the tweet to optimize : {state['tweet']}
"""
    optimize = optimizer_model.invoke(prompt).content
    return {'tweet': optimize, 'iteration': state['iteration']+1}

def eval_result(state: TweetState) :
    if state['evaluation'] == 'approved' or state['iteration'] > state['max_iteration'] :
        return END
    else : 
        return 'optimize'

graph = StateGraph(TweetState)

# add nodes 
graph.add_node('generate', generate)
graph.add_node('evaluate', evaluate)
graph.add_node('optimize', optimize)

graph.add_edge(START, 'generate')
graph.add_edge('generate', 'evaluate')
graph.add_conditional_edges('evaluate', eval_result)
graph.add_edge('optimize', 'evaluate')

initial_state = {
    'topic': 'Evaluating Agentic AI', 
    'iteration': 0,
    'max_iteration': 7
}

workflow = graph.compile()
output = workflow.invoke(initial_state)

print(output['tweet'])
print(output['feedback'])