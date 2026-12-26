"""Write the tables of the reaction finder as text files for the web page: web/materials.csv and web/recipes.json."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    with np.load(ROOT / "models" / "reactions.npz", allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    records = json.loads(z["records"].tobytes())
    number = lambda x, digits: "" if np.isnan(x) else f"{float(x):.{digits}f}".rstrip("0").rstrip(".") or "0"
    lines = ["formula,H kJ/mol,S J/mol/K,theta K,slope uJ/mol/K3,melts K,melting kJ/mol,liquid cp,boils K,error eV/atom,kind (0 computed 1 measured 2 measured gas)"]
    for i, name in enumerate(z["names"].tolist()):
        v = [number(z["H"][i], 3), number(z["S"][i], 3), number(z["theta"][i], 2), number(z["A"][i] * 1e6, 1), number(z["Tm"][i], 1), number(z["Hm"][i], 1),
             number(z["cpL"][i], 2), number(z["Tb"][i], 1), number(z["error"][i], 4), str(int(z["measured"][i]) + int(z["gas"][i]))]
        lines.append(",".join([name, *v]))
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "web"
    (folder / "materials.csv").write_text("\n".join(lines) + "\n", encoding="utf8")
    dump = lambda v: json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    many = lambda d: "{\n" + ",\n".join(f'"{k}":{dump(v)}' for k, v in sorted(d.items(), key=lambda q: int(q[0]))) + "\n}"
    parts = {"elements": dump(z["elements"].tolist()), "mass": dump([round(float(m), 5) for m in z["mass"]]),
             "gas_cp": dump([[float(f"{x:.8g}") for x in row] for row in z["gas_cp"]]), **{k: many(v) for k, v in records.items() if k not in ("titles", "pairs")},
             "pairs": "{" + ",\n".join(f'"{k}":{dump(v)}' for k, v in records["pairs"].items()) + "}",
             "titles": "{\n" + ",\n".join(f"{dump(k)}:{dump(v)}" for k, v in records["titles"].items()) + "\n}"}
    (folder / "recipes.json").write_text("{\n" + ",\n".join(f'"{k}":{v}' for k, v in parts.items()) + "\n}\n", encoding="utf8")


if __name__ == "__main__":
    main()
