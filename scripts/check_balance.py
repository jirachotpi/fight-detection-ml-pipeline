import numpy as np

# กำหนด Path ให้ตรงกับที่เซฟไว้
DATA_DIR = "data/processed/datasets_final/FULL_DATA_step4_v2_olddata_NEW"

# โหลดเฉพาะไฟล์ y (Label) มานับ
y_train = np.load(f"{DATA_DIR}/y_train.npy")
y_val = np.load(f"{DATA_DIR}/y_val.npy")
y_test = np.load(f"{DATA_DIR}/y_test.npy")

def print_stats(name, y):
    normal_count = np.sum(y == 0)
    fight_count = np.sum(y == 1)
    total = len(y)
    print(f"📊 {name} Set (Total: {total:,})")
    print(f"   - Normal (0): {normal_count:,} ({normal_count/total*100:.1f}%)")
    print(f"   - Fight  (1): {fight_count:,} ({fight_count/total*100:.1f}%)\n")

print("="*40)
print_stats("Train", y_train)
print_stats("Val", y_val)
print_stats("Test", y_test)
print("="*40)