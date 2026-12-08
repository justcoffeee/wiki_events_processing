import os
import re
import unicodedata

import pandas as pd

# File cuối của pipeline là data.csv.
# Script này dùng khi có nhiều file kết quả lọc cần gộp (vd nhiều lần chạy).
# Nếu chỉ chạy 1 pipeline đơn: downloading -> processing -> extracting
#   -> filtering đã ra data.csv, không cần chạy merging.
INPUT_FILES = [
    "data_cleaned_1.csv",
    "data_cleaned_2.csv",
    "data_cleaned_3.csv",
]
OUTPUT_FILE = "data.csv"


def normalize_key(name: str) -> str:
    name = unicodedata.normalize("NFC", str(name).strip())
    name = re.sub(r"\s+", " ", name)
    return name.casefold()


def main(input_files=None, output_file=None):
    input_files = input_files or INPUT_FILES
    output_file = output_file or OUTPUT_FILE

    dfs = []
    for path in input_files:
        if not os.path.exists(path):
            print(f"Bo qua (khong thay): {path}")
            continue
        df = pd.read_csv(path, encoding="utf-8-sig")
        if "Nhân vật" not in df.columns:
            print(f"Bo qua (thieu cot 'Nhân vật'): {path}")
            continue
        df["Nhân vật"] = (
            df["Nhân vật"].astype(str).map(lambda s: re.sub(r"\s+", " ", unicodedata.normalize("NFC", s).strip()))
        )
        df["_key"] = df["Nhân vật"].map(normalize_key)
        dfs.append(df)
        print(f"Doc {path}: {len(df)} dong")

    if not dfs:
        print("Khong co file dau vao nao. Ket thuc.")
        return

    # ===== FILE 1 giữ nguyên, FILE 2/3 chỉ giữ người chưa xuất hiện =====
    seen_keys = set()
    filtered = []
    for i, df in enumerate(dfs):
        if i == 0:
            print(f"\nFile 1 ({input_files[i]}): giu {len(df)} dong")
            seen_keys.update(df["_key"].unique())
            filtered.append(df)
        else:
            dup = df["_key"].isin(seen_keys).sum()
            keep = df[~df["_key"].isin(seen_keys)]
            print(f"File {i+1} ({input_files[i]}): trung {dup} dong, giu {len(keep)} dong")
            seen_keys.update(keep["_key"].unique())
            filtered.append(keep)

    # ===== GỘP =====
    final_df = pd.concat(filtered, ignore_index=True)
    final_df = final_df.drop(columns=["_key"], errors="ignore")
    final_df = final_df.sort_values(["Nhân vật", "Năm"], kind="stable").reset_index(drop=True)

    # ===== LƯU (file cuối pipeline) =====
    final_df.to_csv(output_file, index=False, encoding="utf-8-sig")

    print("\n===== TONG KET =====")
    for i, df in enumerate(filtered):
        print(f"File {i+1} giu lai: {len(df)} dong")
    print(f"Tong cuoi: {len(final_df)} dong")
    print(f"Da luu: {output_file}")


if __name__ == "__main__":
    main()
