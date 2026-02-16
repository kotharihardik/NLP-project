import networkx as nx

def reason(G, seeds, hops=2):
    nodes = set(seeds)
    for s in seeds:
        nodes |= set(nx.single_source_shortest_path(G, s, cutoff=hops))
    return list(nodes)
