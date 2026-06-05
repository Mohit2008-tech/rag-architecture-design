"""
Cost calculator for LLM API requests.
Estimates token costs for different models based on input/output tokens.

Per request breakdown:
- System prompt: ~500 tokens (fixed)
- Retrieved context: ~2,000 tokens (from RAG)
- User message: ~100 tokens
- Response: ~300 tokens (output)

Input = System prompt + Retrieved context + User message
Output = Response
"""

# Default token estimates
DEFAULT_SYSTEM_PROMPT_TOKENS = 500
DEFAULT_CONTEXT_TOKENS = 2000
DEFAULT_USER_MESSAGE_TOKENS = 100
DEFAULT_RESPONSE_TOKENS = 300


def calculate_request_cost(
    input_tokens: int,
    output_tokens: int,
    model: str
) -> float:
    """Calculate the cost of an API request based on token usage."""
    pricing = {
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "claude-3.5-sonnet": {"input": 3.00, "output": 15.00},
        "claude-3.5-haiku": {"input": 0.25, "output": 1.25},
    }
    
    if model not in pricing:
        return 0.0
    
    rates = pricing[model]
    # Formula: (input_tokens × input_rate + output_tokens × output_rate) / 1,000,000
    cost = (
        (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000
    )
    return cost


def estimate_tokens(text: str) -> int:
    """Estimate token count from text (rough approximation: ~4 chars per token)."""
    return len(text) // 4


def calculate_request_tokens(
    system_prompt_tokens: int = DEFAULT_SYSTEM_PROMPT_TOKENS,
    context_tokens: int = DEFAULT_CONTEXT_TOKENS,
    user_message_tokens: int = DEFAULT_USER_MESSAGE_TOKENS,
    response_tokens: int = DEFAULT_RESPONSE_TOKENS
) -> dict:
    """
    Calculate total input/output tokens for a RAG request.
    
    Returns:
        Dictionary with input_tokens, output_tokens breakdown
    """
    input_tokens = system_prompt_tokens + context_tokens + user_message_tokens
    output_tokens = response_tokens
    
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "breakdown": {
            "system_prompt": system_prompt_tokens,
            "context": context_tokens,
            "user_message": user_message_tokens,
            "response": response_tokens
        }
    }


def estimate_all_model_costs(
    input_text: str = "",
    output_text: str = "",
    system_prompt_tokens: int = DEFAULT_SYSTEM_PROMPT_TOKENS,
    context_tokens: int = None,
    user_message_tokens: int = None,
    response_tokens: int = None
) -> dict:
    """
    Estimate costs for all available models.
    
    If text is provided, estimates tokens from text.
    Otherwise uses provided token counts or defaults.
    """
    models = ["gpt-4o", "gpt-4o-mini", "claude-3.5-sonnet", "claude-3.5-haiku"]
    
    # Calculate tokens from text or use provided/defaults
    if input_text:
        context_tokens = estimate_tokens(input_text) if context_tokens is None else context_tokens
    else:
        context_tokens = context_tokens or DEFAULT_CONTEXT_TOKENS
    
    user_message_tokens = user_message_tokens or DEFAULT_USER_MESSAGE_TOKENS
    
    if output_text:
        response_tokens = estimate_tokens(output_text)
    else:
        response_tokens = response_tokens or DEFAULT_RESPONSE_TOKENS
    
    # Calculate total tokens
    token_info = calculate_request_tokens(
        system_prompt_tokens=system_prompt_tokens,
        context_tokens=context_tokens,
        user_message_tokens=user_message_tokens,
        response_tokens=response_tokens
    )
    
    input_tokens = token_info["input_tokens"]
    output_tokens = token_info["output_tokens"]
    
    costs = {}
    for model in models:
        cost_per_request = calculate_request_cost(input_tokens, output_tokens, model)
        costs[model] = {
            "cost_per_request": cost_per_request,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "breakdown": token_info["breakdown"]
        }
    
    return costs


def calculate_volume_costs(
    cost_per_request: float,
    requests_per_day: int = 10000
) -> dict:
    """
    Calculate costs at different request volumes.
    
    Args:
        cost_per_request: Cost of a single request
        requests_per_day: Number of requests per day
    
    Returns:
        Dictionary with daily, monthly, yearly cost projections
    """
    daily = cost_per_request * requests_per_day
    monthly = daily * 30
    yearly = daily * 365
    
    return {
        "per_request": cost_per_request,
        "daily": daily,
        "monthly": monthly,
        "yearly": yearly,
        "requests_per_day": requests_per_day
    }


def format_cost(cost: float) -> str:
    """Format cost for display."""
    if cost < 0.01:
        return f"${cost:.6f}"
    elif cost < 1:
        return f"${cost:.4f}"
    elif cost < 1000:
        return f"${cost:.2f}"
    else:
        return f"${cost:,.0f}"


def get_full_cost_report(
    system_prompt_tokens: int = DEFAULT_SYSTEM_PROMPT_TOKENS,
    context_tokens: int = DEFAULT_CONTEXT_TOKENS,
    user_message_tokens: int = DEFAULT_USER_MESSAGE_TOKENS,
    response_tokens: int = DEFAULT_RESPONSE_TOKENS,
    requests_per_day: int = 10000
) -> dict:
    """
    Generate a full cost report for all models with volume projections.
    """
    models = ["gpt-4o", "gpt-4o-mini", "claude-3.5-sonnet", "claude-3.5-haiku"]
    
    token_info = calculate_request_tokens(
        system_prompt_tokens=system_prompt_tokens,
        context_tokens=context_tokens,
        user_message_tokens=user_message_tokens,
        response_tokens=response_tokens
    )
    
    report = {
        "token_breakdown": token_info,
        "requests_per_day": requests_per_day,
        "models": {}
    }
    
    for model in models:
        cost_per_request = calculate_request_cost(
            token_info["input_tokens"],
            token_info["output_tokens"],
            model
        )
        volume_costs = calculate_volume_costs(cost_per_request, requests_per_day)
        report["models"][model] = volume_costs
    
    return report
