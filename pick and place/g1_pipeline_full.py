"""
G1 完整三红牛罐叠放流水线
=========================
依次执行三轮操作，将三个独立的红牛罐叠放成一个四层堆叠。

执行流程:
  第一轮: 关节回位 → 抓取第一个罐子 → 放置到桌面
  第二轮: 关节回位 → 抓取第二个罐子 → 堆叠到第一个上方（2 层）
  第三轮: 关节回位 → 抓取第三个罐子 → 堆叠到最上方（3 层）

用法:
    python3 /userdata/g1_pipeline_full.py
"""

import subprocess
import sys
import time

PYTHON = "/home/galbot/miniconda3/envs/yolo/bin/python3"

JOINT_SCRIPT = "/userdata/examples/g1/python/galbot_robot/set_joint_positions.py"
GRASP_SCRIPT = "/userdata/g1_grasp_best_target.py"
PLACE_SCRIPT = "/userdata/g1_place_after_grasp.py"
ROUND2_SCRIPT = "/userdata/g1_round2_stacked.py"
ROUND3_SCRIPT = "/userdata/g1_round3_stacked.py"

INTER_ROUND_DELAY = 3.0  # 轮间等待（秒）


def run_script(label, script_path, *args):
    """运行一个 Python 脚本并实时打印输出"""
    print(f"\n")
    print(f"{'#' * 70}")
    print(f"# [{label}] {'=' * (60 - len(label) - 4)}")
    print(f"# 运行: {script_path}")
    print(f"{'#' * 70}")
    print()

    cmd = [PYTHON, script_path] + list(args)
    result = subprocess.run(cmd, capture_output=False, text=True)

    if result.returncode != 0:
        print(f"\n[ERROR] [{label}] 脚本执行失败 (code={result.returncode})")
        if result.stderr:
            print(f"  stderr: {result.stderr}")
        sys.exit(1)

    print(f"\n[OK] [{label}] 完成")
    return result


def main():
    print("=" * 70)
    print("  G1 三红牛罐叠放流水线 — 开始")
    print("=" * 70)

    total_start = time.time()

    # =====================================================================
    # 第一轮：关节回位 → 抓取罐子1 → 放置（建立第一个堆叠点）
    # =====================================================================
    print(f"\n{'=' * 70}")
    print("  ▷ 第一轮: 初始抓取与放置")
    print(f"{'=' * 70}")

    run_script("R1-关节回位", JOINT_SCRIPT)
    run_script("R1-抓取", GRASP_SCRIPT)
    run_script("R1-放置", PLACE_SCRIPT)

    print(f"\n[第一轮完成] 罐子已放置在桌面\n")
    time.sleep(INTER_ROUND_DELAY)

    # =====================================================================
    # 第二轮：关节回位 → 抓取罐子2 → 堆叠到罐子1上方（2 层）
    # =====================================================================
    print(f"\n{'=' * 70}")
    print("  ▷ 第二轮: 堆叠到第 2 层")
    print(f"{'=' * 70}")

    run_script("R2-关节回位", JOINT_SCRIPT)
    run_script("R2-堆叠", ROUND2_SCRIPT)

    print(f"\n[第二轮完成] 堆叠至 2 层\n")
    time.sleep(INTER_ROUND_DELAY)

    # =====================================================================
    # 第三轮：关节回位 → 抓取罐子3 → 堆叠到最上方（3 层）
    # =====================================================================
    print(f"\n{'=' * 70}")
    print("  ▷ 第三轮: 堆叠到第 3 层")
    print(f"{'=' * 70}")

    run_script("R3-关节回位", JOINT_SCRIPT)
    run_script("R3-堆叠", ROUND3_SCRIPT)

    total_elapsed = time.time() - total_start

    # =====================================================================
    # 完成
    # =====================================================================
    print(f"\n")
    print(f"{'=' * 70}")
    print(f"  ✅ 全部三轮操作完成！")
    print(f"  总耗时: {total_elapsed:.1f}s ({total_elapsed / 60:.1f} min)")
    print(f"{'=' * 70}")
    print()
    print("  执行序列:")
    print("    第一轮: set_joint_positions → g1_grasp_best_target → g1_place_after_grasp")
    print("    第二轮: set_joint_positions → g1_round2_stacked")
    print("    第三轮: set_joint_positions → g1_round3_stacked")
    print()
    print("  最终状态: 三个红牛罐叠放成三层堆叠")


if __name__ == "__main__":
    main()
