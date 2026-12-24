"""ACW definitions (raw value for each one-hop pair u <- v, before normalisation by graph.py).
common: number of shared neighbours of u and v. degree: number of distinct neighbours of v."""

def eq6e(common, degree):
    return 1.0 + common

def eq4_exclude(common, degree):
    """Eq. 4/5 as written: v's neighbours, not counting the receiving node u.
    ASSUMPTION: 'N 1-and-2-hop(s)' with 'us in E' is read as the direct neighbours of s."""
    return degree - 1.0

def eq4_include(common, degree):
    """Variant that also counts u. Differs from the wording of Eq. 4."""
    return degree * 1.0

ACW = {"eq6e": eq6e, "eq4_exclude": eq4_exclude, "eq4_include": eq4_include}
