# base_utils.py（只写1次，所有文件复用）
import os
import sys

def get_project_root():
    """
    推导项目根目录：
    - 无论哪个文件导入此函数，都能通过调用者的__file__推导根目录
    - 强制将根目录加入sys.path，解决模块导入问题
    """
    # 获取调用者的文件路径（而非base_utils.py的路径）
    frame = sys._getframe(1)  # 1表示调用者的栈帧
    caller_file = frame.f_globals.get("__file__")
    if not caller_file:
        # 若没有调用者（直接运行base_utils.py），则用自身路径
        caller_file = __file__
    caller_abs_path = os.path.abspath(caller_file)
    project_root = os.path.dirname(caller_abs_path)
    # 强制加入sys.path
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    return project_root

# 供其他文件直接使用的全局变量（调用时自动推导）
def init_project_env():
    """初始化项目环境（所有文件导入后先执行此函数）"""
    PROJECT_ROOT = get_project_root()
    # 自动创建output目录（日志/检查点用）
    os.makedirs(os.path.join(PROJECT_ROOT, "output", "logs"), exist_ok=True)
    os.makedirs(os.path.join(PROJECT_ROOT, "output", "checkpoints"), exist_ok=True)
    return PROJECT_ROOT

# 测试（单独运行也能推导根目录）
if __name__ == "__main__":
    root = init_project_env()
    print(f"项目根目录：{root}")
    print(f"sys.path已包含根目录：{root in sys.path}")