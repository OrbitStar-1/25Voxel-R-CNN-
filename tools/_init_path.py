import os
import sys

def add_path(path):
    if path not in sys.path:
        sys.path.insert(0, path)

this_dir = os.path.dirname(__file__)

# 添加项目根目录到Python路径
root_path = os.path.join(this_dir, '..')
add_path(root_path)

# 添加pcdet目录到Python路径
pcdet_path = os.path.join(root_path, 'pcdet')
add_path(pcdet_path)

# 添加tools目录到Python路径
add_path(this_dir)
