"""
Agent Tools 定义
三个核心工具：知识库检索、汇率查询（Mock）、手续费计算（Mock）
"""
from typing import Optional
from langchain_core.tools import tool


def create_kb_search_tool(retriever):
    """
    工厂函数：创建绑定了检索器的知识库检索工具
    （使用闭包注入 retriever 依赖）
    """

    @tool
    def knowledge_base_search(query: str) -> str:
        """
        搜索留学知识库，获取相关政策、流程、费用及【院校申请资格/录取要求】等信息。
        适用于：查询银行电汇流程、外汇政策、支付平台对比、特定院校（如 Oxford, Astrophoria）的申请要求、常见问题解答等。
        
        注意：如果返回结果包含"暂未检索到"，说明知识库中没有相关内容，应调用 enrich_knowledge_from_web 扩充后再搜索。
        
        Args:
            query: 搜索查询，描述你需要了解的信息
        """
        context = retriever.retrieve_as_context(query)
        sources = retriever.get_sources(query)
        
        if not sources:
            return context  # 会返回"暂未检索到"的提示
        
        source_names = list({s["filename"] for s in sources})
        source_info = f"\n\n[来源：{', '.join(source_names)}]"
        
        return context + source_info

    return knowledge_base_search


@tool
def get_exchange_rate(currency_pair: str) -> str:
    """
    查询当前汇率（参考数据，实际汇率以银行当日牌价为准）。
    支持的货币对示例：USD/CNY, AUD/CNY, GBP/CNY, EUR/CNY, CAD/CNY, SGD/CNY, NZD/CNY
    
    Args:
        currency_pair: 货币对，格式如 "USD/CNY" 或 "AUD/CNY"
    """
    # Mock 汇率数据（实际项目可对接央行/汇率API）
    mock_rates = {
        "USD/CNY": 7.2451,
        "AUD/CNY": 4.6823,
        "GBP/CNY": 9.1567,
        "EUR/CNY": 7.8234,
        "CAD/CNY": 5.3421,
        "SGD/CNY": 5.4123,
        "NZD/CNY": 4.2156,
        "JPY/CNY": 0.0489,
        "HKD/CNY": 0.9247,
    }

    pair = currency_pair.upper().replace(" ", "")
    
    if pair in mock_rates:
        rate = mock_rates[pair]
        base, quote = pair.split("/")
        return (
            f"当前参考汇率：1 {base} ≈ {rate} {quote}\n"
            f"（数据仅供参考，实际汇率请以各银行当日外汇牌价为准）\n"
            f"查询时间：2026年3月11日"
        )
    
    # 尝试反向查找
    reverse_pair = "/".join(reversed(pair.split("/")))
    if reverse_pair in mock_rates:
        rate = 1 / mock_rates[reverse_pair]
        base, quote = pair.split("/")
        return (
            f"当前参考汇率：1 {base} ≈ {rate:.4f} {quote}\n"
            f"（数据仅供参考，实际汇率请以各银行当日外汇牌价为准）"
        )
    
    supported = ", ".join(mock_rates.keys())
    return f"不支持的货币对：{currency_pair}。支持的货币对包括：{supported}"


@tool
def calculate_transfer_fee(
    amount_cny: float, method: str, destination: Optional[str] = None
) -> str:
    """
    计算跨境汇款手续费（估算值，实际费用以各机构为准）。
    
    Args:
        amount_cny: 汇款金额（人民币，元）
        method: 汇款方式，可选：bank_transfer（银行电汇）、wise、liuxuehui（留学汇）、panda（熊猫速汇）
        destination: 目的地国家（可选），如：澳大利亚、英国、美国等
    """
    method = method.lower().strip()
    
    fee_structures = {
        "bank_transfer": {
            "name": "银行电汇",
            "fixed_fee_cny": 200,       # 电报费/手续费（约150-200元）
            "intermediary_usd": 20,     # 中转行代理费（约15-30美元）
            "exchange_spread_pct": 0.01, # 汇率价差约1%
            "days": "3-5个工作日",
        },
        "wise": {
            "name": "Wise",
            "fixed_fee_pct": 0.007,     # 约0.7%
            "min_fee_cny": 30,
            "exchange_spread_pct": 0.0, # 使用市场中间价
            "days": "即时-2个工作日",
        },
        "liuxuehui": {
            "name": "留学汇",
            "fixed_fee_cny": 0,         # 部分情况零手续费
            "exchange_spread_pct": 0.007,
            "days": "1-3个工作日",
        },
        "panda": {
            "name": "熊猫速汇",
            "fixed_fee_cny": 50,
            "exchange_spread_pct": 0.006,
            "days": "1-3个工作日",
        },
    }

    if method not in fee_structures:
        supported = ", ".join(fee_structures.keys())
        return f"不支持的汇款方式：{method}。支持的方式：{supported}"

    fee_info = fee_structures[method]
    
    # 计算费用
    fixed_fee = fee_info.get("fixed_fee_cny", 0)
    if "fixed_fee_pct" in fee_info:
        fixed_fee = max(
            amount_cny * fee_info["fixed_fee_pct"],
            fee_info.get("min_fee_cny", 0)
        )
    
    exchange_cost = amount_cny * fee_info.get("exchange_spread_pct", 0)
    intermediary_cost = fee_info.get("intermediary_usd", 0) * 7.25  # 约7.25汇率
    total_cost = fixed_fee + exchange_cost + intermediary_cost
    cost_rate = total_cost / amount_cny * 100

    dest_note = f"（目的地：{destination}）" if destination else ""
    
    return (
        f"汇款方式：{fee_info['name']} {dest_note}\n"
        f"汇款金额：¥{amount_cny:,.0f} 人民币\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"固定手续费：约 ¥{fixed_fee:.0f}\n"
        f"汇率损耗：约 ¥{exchange_cost:.0f}\n"
        f"中转行代理费：约 ¥{intermediary_cost:.0f}\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"综合费用合计：约 ¥{total_cost:.0f}（费率约 {cost_rate:.2f}%）\n"
        f"预计到账时间：{fee_info['days']}\n"
        f"（以上为估算值，实际费用以各机构当日报价为准）"
    )
