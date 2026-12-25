r"""Data loaders and audits (D0 = our own droplet photos). Image coordinates (y down) live here only.

    dataset/{train,test}/images/<sample>_<frame>.jpg ─┐
    dataset/{train,test}/masks/<sample>_<frame>.jpg  ─┼─► d0.py (parse names, load) ─► splits.py (by sample id)
                                                      └─► mask_audit.py (IoU across frames, duplicates)
         (0,0) ───► x
           │   image coords: row r down, col c right;  math coords elsewhere: y = H − 1 − r (up)
           ▼ y
"""
