import argparse, json, os

def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--in_path", type=str, required=True)
    p.add_argument("--out_path", type=str, required=True)
    p.add_argument("--min_score_diff", type=float, default=2.0)
    p.add_argument("--max_len_ratio", type=float, default=3.0)
    return p.parse_args()

def main():
    args = parse()
    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    kept = 0
    total = 0
    with open(args.in_path, "r", encoding="utf-8") as fin, open(args.out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            total += 1
            ex = json.loads(line)
            meta = ex.get("meta", {})
            sd = float(meta.get("score_diff", 0.0))
            lr = float(meta.get("len_ratio", 1.0))
            if sd >= args.min_score_diff and lr <= args.max_len_ratio:
                fout.write(json.dumps(ex, ensure_ascii=False) + "\n")
                kept += 1
    print({"total": total, "kept": kept, "keep_ratio": kept / max(1,total)})

if __name__ == "__main__":
    main()