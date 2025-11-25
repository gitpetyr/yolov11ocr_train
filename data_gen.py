# data_gen.py
import os
import random
import string
import shutil
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# --- 1. 配置参数 ---

# 字符集 (0-9, A-Z)
CHARACTERS = string.digits + string.ascii_uppercase
CLASS_COUNT = len(CHARACTERS)
# 字符到索引的映射
CHAR_MAP = {char: i for i, char in enumerate(CHARACTERS)}

# 图片尺寸
IMG_WIDTH = 160
IMG_HEIGHT = 60

# 验证码长度
MIN_LENGTH = 4
MAX_LENGTH = 6

# 字体设置 (确保 'arial.ttf' 文件在同一目录下)
FONT_PATH = 'arial.ttf'
try:
    FONT = ImageFont.truetype(FONT_PATH, 40)
except IOError:
    print(f"错误：无法加载字体 '{FONT_PATH}'.")
    print("请下载一个 .ttf 字体文件并将其重命名为 'arial.ttf' 放在此脚本旁边。")
    exit()


# 生成数量
NUM_TRAIN = 1000
NUM_VAL = 200

# 输出目录
OUTPUT_DIR = "captcha_dataset"

# --- 2. 核心功能：生成单张图片和标签 ---

def generate_image_and_label():
    """
    生成一张验证码图片及其对应的 YOLO 标签
    """
    # 随机背景色
    bg_color = (random.randint(220, 255), random.randint(220, 255), random.randint(220, 255))
    image = Image.new('RGB', (IMG_WIDTH, IMG_HEIGHT), color=bg_color)
    draw = ImageDraw.Draw(image)

    # 生成随机字符串
    length = random.randint(MIN_LENGTH, MAX_LENGTH)
    text = ''.join(random.choice(CHARACTERS) for _ in range(length))

    yolo_labels = []
    current_x = random.randint(5, 15)  # 初始x坐标

    for char in text:
        # 随机字体颜色
        char_color = (random.randint(0, 100), random.randint(0, 100), random.randint(0, 100))
        # 随机y坐标轻微抖动
        current_y = random.randint(5, 15)

        # 绘制字符并获取边界框
        # draw.textbbox 在 Pillow >= 9.2.0 中可用
        try:
            bbox = draw.textbbox((current_x, current_y), char, font=FONT)
        except AttributeError:
            # 兼容旧版 Pillow
            (width, height) = draw.textsize(char, font=FONT)
            bbox = (current_x, current_y, current_x + width, current_y + height)
            
        draw.text((current_x, current_y), char, fill=char_color, font=FONT)

        # [x1, y1, x2, y2]
        x1, y1, x2, y2 = bbox

        # --- 计算 YOLO 格式 ---
        class_id = CHAR_MAP[char]
        
        box_width = x2 - x1
        box_height = y2 - y1
        
        # 中心点坐标
        x_center = (x1 + box_width / 2) / IMG_WIDTH
        y_center = (y1 + box_height / 2) / IMG_HEIGHT
        
        # 归一化宽高
        norm_width = box_width / IMG_WIDTH
        norm_height = box_height / IMG_HEIGHT

        # 限制值在0-1之间 (防止边界溢出)
        x_center = max(0, min(1, x_center))
        y_center = max(0, min(1, y_center))
        norm_width = max(0, min(1, norm_width))
        norm_height = max(0, min(1, norm_height))

        yolo_labels.append(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_width:.6f} {norm_height:.6f}")

        # 更新下一个字符的x坐标
        current_x += (box_width + random.randint(0, 5))

    # --- 添加干扰元素 ---
    
    # 干扰线
    for _ in range(random.randint(3, 5)):
        x1 = random.randint(0, IMG_WIDTH)
        y1 = random.randint(0, IMG_HEIGHT)
        x2 = random.randint(0, IMG_WIDTH)
        y2 = random.randint(0, IMG_HEIGHT)
        line_color = (random.randint(150, 220), random.randint(150, 220), random.randint(150, 220))
        draw.line([(x1, y1), (x2, y2)], fill=line_color, width=2)

    # 噪点 (可选，但可能降低检测精度)
    # for _ in range(50):
    #     x = random.randint(0, IMG_WIDTH)
    #     y = random.randint(0, IMG_HEIGHT)
    #     draw.point((x, y), fill=bg_color)

    # 轻微模糊
    image = image.filter(ImageFilter.SMOOTH_MORE)

    return image, "\n".join(yolo_labels), text

# --- 3. 创建数据集结构 ---

def create_dataset():
    """
    创建并保存整个数据集
    """
    # 清理旧目录
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)

    # 创建目录结构
    paths = {
        "train_img": os.path.join(OUTPUT_DIR, "images", "train"),
        "train_lbl": os.path.join(OUTPUT_DIR, "labels", "train"),
        "val_img": os.path.join(OUTPUT_DIR, "images", "val"),
        "val_lbl": os.path.join(OUTPUT_DIR, "labels", "val"),
    }
    for path in paths.values():
        os.makedirs(path, exist_ok=True)

    # --- 生成训练集 ---
    print(f"正在生成 {NUM_TRAIN} 张训练图片...")
    for i in range(NUM_TRAIN):
        img, label_str, text = generate_image_and_label()
        
        filename = f"captcha_{i:04d}"
        img_path = os.path.join(paths["train_img"], f"{filename}.png")
        lbl_path = os.path.join(paths["train_lbl"], f"{filename}.txt")

        img.save(img_path)
        with open(lbl_path, 'w') as f:
            f.write(label_str)

    # --- 生成验证集 ---
    print(f"正在生成 {NUM_VAL} 张验证图片...")
    for i in range(NUM_VAL):
        img, label_str, text = generate_image_and_label()
        
        filename = f"captcha_val_{i:04d}"
        img_path = os.path.join(paths["val_img"], f"{filename}.png")
        lbl_path = os.path.join(paths["val_lbl"], f"{filename}.txt")

        img.save(img_path)
        with open(lbl_path, 'w') as f:
            f.write(label_str)

    # --- 4. 生成 captcha.yaml 文件 ---
    yaml_path = os.path.join(OUTPUT_DIR, "captcha.yaml")
    
    # 将字符列表转换为YAML格式的 'names'
    names_list = [f"'{char}'" for char in CHARACTERS]
    
    yaml_content = f"""
# 数据集配置文件
train: {os.path.abspath(paths['train_img'])}
val: {os.path.abspath(paths['val_img'])}

# 类别
nc: {CLASS_COUNT}
names: [{', '.join(names_list)}]
"""
    
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)

    print("\n--- 数据集生成完毕! ---")
    print(f"数据集保存在: {os.path.abspath(OUTPUT_DIR)}")
    print(f"配置文件已生成: {os.path.abspath(yaml_path)}")

if __name__ == "__main__":
    create_dataset()