# train.py
import os
import torch
from ultralytics import YOLO

def main():
    # --- 1. 检查环境 ---
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"正在使用设备: {device}")
    if device == 'cpu':
        print("警告：未检测到 CUDA (GPU)。训练将会非常缓慢。")

    # --- 2. 定义路径 ---
    # 假设 data_gen.py 在同一目录下运行
    # 它会生成 'captcha_dataset/captcha.yaml'
    DATA_CONFIG_PATH = os.path.join('captcha_dataset', 'captcha.yaml')

    if not os.path.exists(DATA_CONFIG_PATH):
        print(f"错误：未找到配置文件 '{DATA_CONFIG_PATH}'")
        print("请先运行 'python data_gen.py' 来生成数据集。")
        return

    # --- 3. 加载模型 ---
    
    # 我们从 yolo11n (nano) 开始训练，因为它速度快且适用于简单任务
    # 您也可以选择 yolo11s.pt, yolo11m.pt 等
    model = YOLO('yolo11n.pt') 
    
    print("YOLOv11 模型加载成功。")

    # --- 4. 开始训练 ---
    print(f"开始训练，使用配置文件: {DATA_CONFIG_PATH}")

    try:
        # 训练参数:
        # data: 配置文件路径
        # epochs: 训练轮次，对于验证码识别，100-200 轮通常足够
        # imgsz: 输入图片尺寸。我们的图片是 160x60，
        #        使用 160 是最高效的，但 640 是YOLO的常用尺寸。
        #        我们使用 160 来匹配数据。
        # batch: 批大小，根据您的 GPU 显存调整 (-1 为自动)
        # name: 训练结果保存的文件夹名
        
        results = model.train(
            data=DATA_CONFIG_PATH,
            epochs=150,          
            imgsz=160,          # 使用接近我们生成尺寸 (160x60) 的大小
            batch=16,
            name='yolo11_captcha_ocr',
            device=device
        )
        
        print("\n--- 训练完成 ---")
        print(f"最佳模型保存在: {results.save_dir}")

    except Exception as e:
        print(f"训练过程中发生错误: {e}")

if __name__ == '__main__':
    main()