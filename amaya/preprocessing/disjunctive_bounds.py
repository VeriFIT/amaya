"""
Simplification of the hard bounds that are direct children of a disjunction.

For every variable `x`, the hard bounds on `x` among the children of an OR are replaced by the weakest
lower bound and the weakest upper bound:

    (or (x >= 3) (x >= 5) phi)          --->   (or (x >= 3) phi)
    (or (x <= 300) (x >= 301) phi)      --->   True       (every integer satisfies one of the two bounds)

The second case applies when the weakest lower bound `x >= a` and the weakest upper bound `x <= b` satisfy
`b >= a - 1`. The rewrite is an equivalence and does not depend on the solution domain.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from amaya.relations_structures import (
    AST_Connective,
    AST_Negation,
    AST_Quantifier,
    ASTp_Node,
    BoolLiteral,
    Bound_Type,
    Connective_Type,
    Relation,
    Var,
    get_hard_bound_semantics,
)


def merge_hard_bounds_in_disjunctions(root_node: ASTp_Node) -> ASTp_Node:
    """ Apply the rewrite described in the module docstring to every OR of the formula, bottom-up. """
    match root_node:
        case AST_Connective():
            new_children = tuple(merge_hard_bounds_in_disjunctions(child) for child in root_node.children)
            if root_node.type != Connective_Type.OR:
                if new_children == root_node.children:
                    return root_node
                return AST_Connective(referenced_vars=root_node.referenced_vars, type=root_node.type,
                                      children=new_children)
            return _merge_hard_bounds_among_disjuncts(root_node, new_children)

        case AST_Negation():
            new_child = merge_hard_bounds_in_disjunctions(root_node.child)
            if new_child is root_node.child:
                return root_node
            if isinstance(new_child, BoolLiteral):
                return BoolLiteral(not new_child.value)
            return AST_Negation(referenced_vars=root_node.referenced_vars, child=new_child)

        case AST_Quantifier():
            new_child = merge_hard_bounds_in_disjunctions(root_node.child)
            if new_child is root_node.child:
                return root_node
            if isinstance(new_child, BoolLiteral):
                return new_child
            return AST_Quantifier(referenced_vars=root_node.referenced_vars, bound_vars=root_node.bound_vars,
                                  child=new_child)

        case _:
            return root_node


def _merge_hard_bounds_among_disjuncts(disjunction: AST_Connective, disjuncts: Tuple[ASTp_Node, ...]) -> ASTp_Node:
    weakest_lower_bound_per_var: Dict[Var, Tuple[int, Relation]] = {}
    weakest_upper_bound_per_var: Dict[Var, Tuple[int, Relation]] = {}
    other_disjuncts: List[ASTp_Node] = []

    for disjunct in disjuncts:
        if isinstance(disjunct, Relation) and disjunct.is_hard_bound() and disjunct.coefs[0] != 0:
            bound_type, bound_var, bound_value = get_hard_bound_semantics(disjunct)
            if bound_type == Bound_Type.LOWER:
                known_lower_bound = weakest_lower_bound_per_var.get(bound_var)
                if known_lower_bound is None or bound_value < known_lower_bound[0]:
                    weakest_lower_bound_per_var[bound_var] = (bound_value, disjunct)
            else:
                known_upper_bound = weakest_upper_bound_per_var.get(bound_var)
                if known_upper_bound is None or bound_value > known_upper_bound[0]:
                    weakest_upper_bound_per_var[bound_var] = (bound_value, disjunct)
            continue
        other_disjuncts.append(disjunct)

    for bound_var, (lower_bound_value, _) in weakest_lower_bound_per_var.items():
        upper_bound = weakest_upper_bound_per_var.get(bound_var)
        if upper_bound is not None and upper_bound[0] >= lower_bound_value - 1:
            return BoolLiteral(True)

    kept_bounds = [bound for _, bound in weakest_lower_bound_per_var.values()]
    kept_bounds += [bound for _, bound in weakest_upper_bound_per_var.values()]
    if len(kept_bounds) + len(other_disjuncts) == len(disjuncts):
        if disjuncts == disjunction.children:
            return disjunction
        return AST_Connective(referenced_vars=disjunction.referenced_vars, type=Connective_Type.OR, children=disjuncts)

    # Keep the remaining bounds in their input order.
    kept_bound_ids = {id(bound) for bound in kept_bounds}
    new_disjuncts = tuple(disjunct for disjunct in disjuncts
                          if not (isinstance(disjunct, Relation) and disjunct.is_hard_bound()
                                  and disjunct.coefs[0] != 0) or id(disjunct) in kept_bound_ids)
    if len(new_disjuncts) == 1:
        return new_disjuncts[0]
    return AST_Connective(referenced_vars=disjunction.referenced_vars, type=Connective_Type.OR, children=new_disjuncts)
