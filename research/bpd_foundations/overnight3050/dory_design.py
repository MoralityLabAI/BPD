"""Frozen roster selection for the Dory development pilot."""
FIT_ROOTS=tuple(range(1261901,1261905))
DEV_ROOTS=tuple(range(1261911,1261923))
FIT_INDICES=(0,1,4,5,8,9,10,11,12,13,24,25,26,27,28,29)
DEV_INDICES=tuple(range(8))+tuple(range(64,72))
def opposite(n,group):
    if group=='dev': return n+64 if n<64 else n-64
    if group!='fit': raise ValueError('unknown group')
    start,half=(0,4) if n<8 else (8,16)
    return n+half if n-start<half else n-half
