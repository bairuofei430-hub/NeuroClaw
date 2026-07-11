from pick_place_api import pick_and_place, robot_initialize, robot_shutdown

if __name__ == "__main__":
    # 1. 全局只初始化一次！
    init_ok = robot_initialize()
    if not init_ok:
        print("机器人初始化失败，退出程序")
        exit(1)

    # 2. 直接导入函数调用
    test_pick = [0.5157111887120664, 0.5268734697839076, 0.8056501315734748, 0, 0, 0, 1]
    test_place = [0.4984639452973578, 0.42206530734791325, 0.8491162488726216, 0, 0, 0, 1]
    pick_and_place(test_pick, test_place)

    # 3. 程序结束释放
    robot_shutdown()
