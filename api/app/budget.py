import asyncpg


async def is_daily_budget_exceeded(
    pg_pool: asyncpg.Pool, daily_budget_usd: float
) -> tuple[bool, float]:
    row = await pg_pool.fetchrow(
        "SELECT COALESCE(total_cost_usd, 0) AS spent FROM daily_usage WHERE usage_date = CURRENT_DATE"
    )
    spent = float(row["spent"]) if row else 0.0
    return spent >= daily_budget_usd, spent


async def record_daily_usage(
    pg_pool: asyncpg.Pool,
    *,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float,
) -> None:
    total_tokens = max(0, input_tokens) + max(0, output_tokens)
    await pg_pool.execute(
        """
        INSERT INTO daily_usage (usage_date, total_tokens, total_cost_usd, request_count)
        VALUES (CURRENT_DATE, $1, $2, 1)
        ON CONFLICT (usage_date) DO UPDATE SET
            total_tokens = daily_usage.total_tokens + EXCLUDED.total_tokens,
            total_cost_usd = daily_usage.total_cost_usd + EXCLUDED.total_cost_usd,
            request_count = daily_usage.request_count + 1
        """,
        total_tokens,
        round(cost_usd, 6),
    )
