# Build from snack_checkout with the Windows packaging environment.
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, copy_metadata

root = Path(SPECPATH).parent
assets = [
    ("outputs/rpc_syn_45000/weights/best.pt", "outputs/rpc_syn_45000/weights"),
    ("outputs/rpc20_syn_render_ft_synval/weights/best.pt", "outputs/rpc20_syn_render_ft_synval/weights"),
    ("data/processed/rpc/products.json", "data/processed/rpc"),
    ("data/processed/rpc20_syn/products.json", "data/processed/rpc20_syn"),
    ("configs/rpc_prices.json", "configs"),
]
analysis = Analysis(
    [str(root / "scripts/rpc_camera_gui.py")],
    pathex=[str(root)],
    datas=[(str(root / source), target) for source, target in assets]
    + collect_data_files("ultralytics")
    + copy_metadata("ultralytics"),
)
exe = EXE(
    PYZ(analysis.pure),
    analysis.scripts,
    analysis.binaries,
    analysis.datas,
    name="RPC-Checkout",
    console=False,
    upx=False,
)
