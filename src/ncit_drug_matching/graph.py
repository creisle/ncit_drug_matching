from collections.abc import Iterable

import networkx as nx

from .parse_therapy import expand_therapy_aliases, generate_ancestors, generate_children
from .util import read_jsonl


def filter_code_names(names: Iterable[str], codes: set[str]):
    """Remove names that duplicate NCIT codes, comparing codes without case sensitivity."""
    return [n for n in names if n.lower() not in codes]


class NCItGraph:
    def __init__(self, filename=None, *, cache_dir=None, ncit_version=None):
        """Load a drug graph from an explicit filename or prepare it in the configured cache."""
        if filename is None:
            from .cache import ensure_graph_file

            filename = str(ensure_graph_file(cache_dir, ncit_version))
        from .cache import read_build_metadata

        self.build_metadata = read_build_metadata(filename)
        self.ncit_version = (
            self.build_metadata.get("ncit_version") if self.build_metadata else None
        )
        self.filename = filename
        self.md5checksum = None
        df = read_jsonl(filename)
        self.term2node: dict[str, set[str]] = {}
        self.node2term: dict[str, set[str]] = {}
        self.node2preferred_name = {}
        self.code2name: dict[str, set[str]] = {}
        self.name2code: dict[str, set[str]] = {}
        self.code2definition: dict[str, str] = {}
        self.g = nx.DiGraph()

        print(df.columns.tolist())
        all_codes = set().union(*df.codes.tolist())

        # exclude names that are also a code
        df["names"] = df.names.apply(lambda names: filter_code_names(names, all_codes))

        for _, row in df.iterrows():
            definitions = row.get("definitions")
            if isinstance(definitions, dict):
                self.code2definition.update(
                    (code.casefold(), definition)
                    for code, definition in definitions.items()
                    if isinstance(definition, str) and definition.strip()
                )
            for name in row["names"]:
                self.term2node.setdefault(name, set()).add(row["group_id"])

                for code in row["codes"]:
                    self.name2code.setdefault(name, set()).add(code)
                    self.code2name.setdefault(code, set()).add(name)
            for code in row["codes"]:
                self.term2node.setdefault(code, set()).add(row["group_id"])
            self.node2preferred_name[row["group_id"]] = row["preferred_name"]
            self.g.add_node(row["group_id"])

        for _, row in df.iterrows():
            for parent_code in row["parents"]:
                for parent_node in self.term2node.get(parent_code, []):
                    self.g.add_edge(parent_node, row["group_id"])

        for term, nodes in self.term2node.items():
            for node in nodes:
                self.node2term.setdefault(node, set()).add(term)

    def get_md5checksum(self):
        """Compute and memoize the graph file checksum used to identify matching-cache entries."""
        if self.md5checksum is None:
            import hashlib

            # Open the file in binary read mode ('rb')
            with open(self.filename, "rb") as f:
                # Compute the digest directly
                digest = hashlib.file_digest(f, "md5")

            # Get the readable hexadecimal string
            self.md5checksum = digest.hexdigest()
        return self.md5checksum

    def get_preferred_name(self, term, default_value=None):
        """Return the preferred name of the first mapped node, or the fallback for an empty mapping."""
        for node in sorted(self.term2node[term]):
            return self.node2preferred_name[node]
        return default_value

    def get_definition(self, code: str, default_value=None):
        """Return a code's definition (case-insensitive), or the fallback if unavailable."""
        return self.code2definition.get(code.casefold(), default_value)

    def expand_terms(self, terms: Iterable[str]) -> set[str]:
        """Return input terms and all synonyms associated with their mapped graph nodes."""
        if isinstance(terms, str):
            raise ValueError("terms should be a list/set not a string")
        result = set(terms)
        for term in terms:
            for node in self.term2node.get(term, []):
                result.update(self.node2term[node])
        return result

    def shortest_paths(
        self, drug_names1: Iterable[str], drug_names2: Iterable[str]
    ) -> list[list[str]]:
        """Return directed shortest paths between all nodes mapped from the two term collections. Inludes the src and dst"""
        if isinstance(drug_names1, str):
            raise ValueError("drug_names1 should be a set not a string")
        if isinstance(drug_names2, str):
            raise ValueError("drug_names2 should be a set not a string")
        drug_names1 = expand_therapy_aliases(drug_names1)
        drug_names2 = expand_therapy_aliases(drug_names2)

        d1_nodes = set()
        for d1_term in drug_names1:
            d1_nodes.update(self.term2node.get(d1_term, []))

        d2_nodes = set()
        for d2_term in drug_names2:
            d2_nodes.update(self.term2node.get(d2_term, []))

        result = []
        for d1 in d1_nodes:
            for d2 in d2_nodes:
                if d1 == d2:
                    result.append([d1])
                    continue
                try:
                    result.append(nx.shortest_path(self.g, d1, d2))
                except nx.NetworkXNoPath:
                    pass
        return result

    def common_ancestors(
        self,
        drug_names1: Iterable[str],
        drug_names2: Iterable[str],
        distance_restriction: int | None = None,
    ) -> list[tuple[str, int, int]]:
        """Return common ancestor names (preferred) and path lengths, including each endpoint in the lengths.
        Orders result by ascending total distance

        Args:
            distance_restriction: Keep ancestors whose shorter path length does not exceed this value.
        """
        result = []
        drug_names1 = expand_therapy_aliases(drug_names1)
        drug_names2 = expand_therapy_aliases(drug_names2)
        d1_ancestors = self.less_specific(drug_names1)
        d2_ancestors = self.less_specific(drug_names2)
        common_ancestors = expand_therapy_aliases(d1_ancestors & d2_ancestors)

        d1_nodes = set()
        for d1_term in drug_names1:
            d1_nodes.update(self.term2node.get(d1_term, []))

        d2_nodes = set()
        for d2_term in drug_names2:
            d2_nodes.update(self.term2node.get(d2_term, []))

        ancestor_nodes = set()
        for term in common_ancestors:
            ancestor_nodes.update(self.term2node.get(term, []))

        for d1 in d1_nodes:
            for d2 in d2_nodes:
                if d1 == d2:
                    result.append((d1, 0, 0))
                    continue
                for common_ancestor in ancestor_nodes:
                    try:
                        d1_distance = len(nx.shortest_path(self.g, common_ancestor, d1))
                        d2_distance = len(nx.shortest_path(self.g, common_ancestor, d2))
                        result.append((common_ancestor, d1_distance, d2_distance))
                    except nx.NetworkXNoPath:
                        pass

        result = sorted(result, key=lambda x: (min(x[1:]), max(x[1:])))
        if distance_restriction is not None:
            result = [r for r in result if min(r[1:]) <= distance_restriction]
        result = {
            (self.node2preferred_name.get(c, c), d1, d2) for (c, d1, d2) in result
        }
        return sorted(result, key=lambda x: sum([x[1], x[2]]))

    def more_specific(
        self, input_terms: Iterable[str], maxdepth: int | None = None
    ) -> set[str]:
        """Expand aliases and generated children, then return descendant terms up to maxdepth. Returns term names"""
        if isinstance(input_terms, str):
            raise ValueError("input_terms must be a list or set")
        therapies = self.expand_terms(input_terms)

        terms_to_follow = set(therapies)

        for name in list(therapies):
            for child in generate_children(name):
                terms_to_follow.add(child)
        terms_to_follow.update(self.expand_terms(terms_to_follow))

        nodes = set()

        for term in terms_to_follow:
            for node in self.term2node.get(term, []):
                nodes.add(node)
                if self.g.has_node(node):
                    if maxdepth is None:
                        nodes.update(nx.descendants(self.g, node))
                    else:
                        nodes.update(
                            {
                                child
                                for _, child in nx.bfs_edges(
                                    self.g, node, depth_limit=maxdepth
                                )
                            }
                        )

        result = terms_to_follow
        for node in nodes:
            result.update({t.casefold().strip() for t in self.node2term.get(node, [])})

        return result

    def less_specific(
        self, input_terms: Iterable[str], maxdepth: int | None = None
    ) -> set[str]:
        """Expand aliases and generated parents, then return ancestor terms up to maxdepth. Returns term names"""
        if isinstance(input_terms, str):
            raise ValueError("input_terms must be a list or set")
        therapies = self.expand_terms(input_terms)

        terms_to_follow = set(therapies)

        for name in list(therapies):
            for parent in generate_ancestors(name):
                terms_to_follow.add(parent)
        terms_to_follow.update(self.expand_terms(terms_to_follow))

        nodes = set()
        for term in terms_to_follow:
            for node in self.term2node.get(term, []):
                nodes.add(node)
                if self.g.has_node(node):
                    if maxdepth is None:
                        nodes.update(nx.ancestors(self.g, node))
                    else:
                        nodes.update(
                            {
                                parent
                                for parent, _ in nx.bfs_edges(
                                    self.g, node, reverse=True, depth_limit=maxdepth
                                )
                            }
                        )

        result = terms_to_follow
        for node in nodes:
            result.update({t.casefold().strip() for t in self.node2term.get(node, [])})

        return result
