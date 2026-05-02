def main(api_response, portfolio_csv):
    import json

    # --- 1. 处理市场数据 ---
    try:
        data = json.loads(api_response)
        if "values" not in data:
            return {"kline_text": "API无数据", "portfolio_status": "无法计算"}

        raw_list = data["values"]
        # 获取最新现价
        current_price = float(raw_list[0]['close'])
        current_date = raw_list[0]['datetime']

        # 生成K线CSV (取最近30天)
        kline_text = "Date,Open,High,Low,Close,Volume\n"
        for item in raw_list[:30]: 
            kline_text += f"{item['datetime']}, {item['open']}, {item['high']}, {item['low']}, {item['close']}, {item['volume']}\n"

    except Exception as e:
        return {"kline_text": f"市场数据错误: {str(e)}", "portfolio_status": "无法获取行情"}

    # --- 2. 解析多行持仓数据 ---
    total_cost = 0.0
    total_qty = 0.0
    details_text = ""

    try:
        # 兼容中文逗号，处理换行符
        cleaned_csv = portfolio_csv.replace('，', ',')
        lines = cleaned_csv.strip().splitlines()

        for line in lines:
            if not line.strip(): continue
            parts = line.split(',')

            if len(parts) >= 3:
                p_date = parts[0].strip()
                p_price = float(parts[1].strip())
                p_qty = float(parts[2].strip())

                cost = p_price * p_qty
                total_cost += cost
                total_qty += p_qty

                # 单笔盈亏计算
                item_profit = (current_price - p_price) * p_qty
                icon = "🟢" if item_profit > 0 else "🔴"
                details_text += f"- {p_date} 买入: ${p_price} x {p_qty}股 | 盈亏: {icon} {item_profit:.1f}\n"

        # 汇总
        if total_qty > 0:
            avg_price = total_cost / total_qty
            total_pl = (current_price * total_qty) - total_cost
            pl_rate = (total_pl / total_cost) * 100
            status = "🎉 盈利" if total_pl > 0 else "😭 亏损"

            summary = (
                f"【当前行情】现价: ${current_price}\n"
                f"【账户总览】持仓: {total_qty}股 | 均价: ${avg_price:.2f}\n"
                f"【浮动盈亏】{status} ${total_pl:.2f} ({pl_rate:.2f}%)\n"
                f"【明细】\n{details_text}"
            )
        else:
            summary = "无有效持仓数据"

    except Exception as e:
        summary = f"计算出错: {str(e)}"

    return {
        "kline_text": kline_text,
        "portfolio_status": summary
    }
