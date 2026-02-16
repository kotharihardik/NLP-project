def reason(G, nodes, must_include_pages=None):
    if not must_include_pages:
        return nodes
    filtered = []
    for n in nodes:
        if G.nodes[n]["page"] in must_include_pages:
            filtered.append(n)
    return filtered
