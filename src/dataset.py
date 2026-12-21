"""把本機的資料夾位置寫進 YOLO 讀取的設定檔。"""

from pathlib import Path

import yaml

from .config import DATA_CONFIG, EXPECTED_NAMES


def prepare_data_yaml(dataset_dir: Path, *, supplement: Path | None = None) -> Path:
    """檢查圖片路徑和類別順序，建立新的 YAML 設定檔並回傳檔案路徑。"""

    src_yaml = dataset_dir / "data.yaml"
    # 資料集裡沒有自己的設定檔時，就使用專案共用的設定。
    if not src_yaml.is_file():
        src_yaml = DATA_CONFIG

    with open(src_yaml, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    root_abs = dataset_dir.resolve()
    data["path"] = root_abs.as_posix()

    train_candidate = root_abs / "train" / "images"
    valid_candidate = root_abs / "valid" / "images"
    val_candidate = root_abs / "val" / "images"
    test_candidate = root_abs / "test" / "images"

    # 設定訓練集
    if train_candidate.is_dir():
        data["train"] = "train/images"
    else:
        raise FileNotFoundError(
            f"找不到訓練集：{train_candidate}"
        )

    # 設定驗證集
    if valid_candidate.is_dir():
        data["val"] = "valid/images"

    elif val_candidate.is_dir():
        data["val"] = "val/images"

    else:
        raise FileNotFoundError("找不到驗證集資料夾")

    # 設定測試集
    if test_candidate.is_dir():
        data["test"] = "test/images"
    else:
        data.pop("test", None)

    # 確認類別設定
    names = data.get("names", [])

    if not names:
        raise ValueError("data.yaml 缺少 names 類別設定")

    if data.get("nc", len(names)) != len(names):
        raise ValueError("data.yaml 的 nc 與 names 數量不一致")

    # 確認類別及 ID 順序正確
    # 有些設定用編號當鍵，有些直接列出名稱。先統一順序，再檢查類別。
    if isinstance(names, dict):

        names_dict = {
            int(k): str(v)
            for k, v in names.items()
        }

        if set(names_dict) != set(range(len(EXPECTED_NAMES))):
            raise ValueError("data.yaml 的類別 ID 設定錯誤")

        actual_names = [
            names_dict[i]
            for i in range(len(EXPECTED_NAMES))
        ]

    else:
        actual_names = list(names)

    if actual_names != EXPECTED_NAMES:
        raise ValueError(
            f"資料集類別或順序不一致：{actual_names}"
        )

    # 輸出修正後的 YAML
    resolved_yaml = root_abs / "resolved_data.yaml"
    # 補充照片只加到訓練集，驗證和測試仍使用原本的圖片。
    if supplement is not None:
        extra = supplement.resolve() / "train" / "images"
        if not extra.is_dir() or extra.samefile(train_candidate):
            raise ValueError(f"Invalid supplemental training directory: {extra}")
        data["train"] = [train_candidate.as_posix(), extra.as_posix()]
        resolved_yaml = supplement / "resolved_data.yaml"

    with open(resolved_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            data,
            f,
            allow_unicode=True,
            sort_keys=False
        )

    return resolved_yaml
