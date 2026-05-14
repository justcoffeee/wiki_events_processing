import pandas as pd

# Đọc file
df1 = pd.read_csv("data_cleaned_1.csv", encoding="utf-8-sig")
df2 = pd.read_csv("data_cleaned_2.csv", encoding="utf-8-sig")
df3 = pd.read_csv("data_cleaned_3.csv", encoding="utf-8-sig")

# Chuẩn hóa tên
for df in [df1, df2, df3]:
    df["Nhân vật"] = (
        df["Nhân vật"]
        .astype(str)
        .str.strip()
    )

# ===== FILE 1 =====
people_1 = set(df1["Nhân vật"])

# ===== FILE 2 =====
duplicates_2 = set(df2["Nhân vật"]).intersection(people_1)

print("\n=== Nhân vật trùng giữa file 1 và file 2 ===")
for name in sorted(duplicates_2):
    print(name)

df2_filtered = df2[
    ~df2["Nhân vật"].isin(people_1)
]

# ===== FILE 3 =====
people_after_2 = people_1.union(
    set(df2_filtered["Nhân vật"])
)

duplicates_3 = set(df3["Nhân vật"]).intersection(people_after_2)

print("\n=== Nhân vật trùng giữa file 3 và các file trước ===")
for name in sorted(duplicates_3):
    print(name)

df3_filtered = df3[
    ~df3["Nhân vật"].isin(people_after_2)
]

# ===== GỘP =====
final_df = pd.concat(
    [df1, df2_filtered, df3_filtered],
    ignore_index=True
)

# ===== LƯU =====
final_df.to_csv(
    "merged_unique_people.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== TỔNG KẾT =====")
print(f"File 1: {len(df1)} dòng")
print(f"File 2 giữ lại: {len(df2_filtered)} dòng")
print(f"File 3 giữ lại: {len(df3_filtered)} dòng")
print(f"Tổng cuối: {len(final_df)} dòng")
print("Đã lưu: merged_unique_people.csv")