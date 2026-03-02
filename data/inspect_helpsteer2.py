import json
from datasets import load_dataset

def main():
    ds = load_dataset("nvidia/HelpSteer2", split="train")
    print("len =", len(ds))
    print("columns =", ds.column_names)
    print("sample[0] keys =", list(ds[0].keys()))
    print("sample[0] =", json.dumps(ds[0], ensure_ascii=False, indent=2)[:4000])

if __name__ == "__main__":
    main()