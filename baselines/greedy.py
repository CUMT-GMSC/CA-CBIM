import numpy as np

def _full_cap_greedy(rr_data, budget, caps, weights):
    """按未覆盖 RR 边际增益乘权重选点，选中后把节点填至响应上限。"""
    allocation = np.zeros(len(caps))
    selected, covered_rr = set(), set()
    remaining = float(budget)
    while remaining > 1e-12 and len(selected) < len(caps):
        best_node, best_key = None, (-1.0, -1)
        for node in range(len(caps)):
            if node in selected:
                continue
            gain = len(rr_data.node_rr[node] - covered_rr)
            key = (float(gain * weights[node]), gain)
            if key > best_key:
                best_node, best_key = node, key
        if best_node is None:
            break
        added = min(float(caps[best_node]), remaining)
        allocation[best_node] = added
        remaining -= added
        selected.add(best_node)
        if added >= caps[best_node] - 1e-12:
            covered_rr |= rr_data.node_rr[best_node]
    return allocation

def paper_power_cap_greedy(rr_data, budget, params):
    """授权的共同输入适配：保留原文饱和选点与余量分配结构。

    幂响应在零点的导数可为0或无穷，采用饱和端点平均斜率1/cap。
    这不是原文f'(0)的数学恒等替换，不外推仿射情形的近似保证。
    不增加连续小步、水填充、局部搜索或额外起点。
    """
    return _full_cap_greedy(rr_data, budget, params["cap"], 1.0 / params["cap"])
