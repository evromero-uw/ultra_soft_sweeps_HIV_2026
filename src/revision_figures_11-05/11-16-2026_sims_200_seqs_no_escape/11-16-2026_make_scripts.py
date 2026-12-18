import os as _os


def _find_root():
    """Repository root: $HIV_LINKAGE_ROOT, else the nearest parent of the cwd containing bin/ and src/."""
    root = _os.environ.get('HIV_LINKAGE_ROOT')
    if root:
        return root.rstrip('/') + '/'
    curr = _os.path.abspath(_os.getcwd())
    while curr != _os.path.dirname(curr):
        if _os.path.isdir(_os.path.join(curr, 'bin')) and _os.path.isdir(_os.path.join(curr, 'src')):
            return curr + '/'
        curr = _os.path.dirname(curr)
    raise RuntimeError('Set HIV_LINKAGE_ROOT to the repository root')


ROOT = _find_root()
HXB2_PATH = ROOT + 'data/hxb2_nuc_env.txt'

import os
from string import Template
from snakemake.script import snakemake

# Copy the (parameter-free) no-escape SLiM template into each replicate directory
OUT_DIR_PATH = snakemake.params.out_sim_dir
IN_SIM_TEMPLATE = snakemake.params.in_sim_template
rep = snakemake.wildcards.rep

os.makedirs(OUT_DIR_PATH, exist_ok=True)
script_name = os.path.join(OUT_DIR_PATH, f'sim_origins_0_min_0_rep_{rep}.slim')
with open(IN_SIM_TEMPLATE) as f_in, open(script_name, 'w') as f_out:
    f_out.write(Template(f_in.read()).safe_substitute(hxb2_path=HXB2_PATH))
