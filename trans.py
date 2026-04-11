import subprocess
import sys

# 定义路径变量（方便修改）
input_path = "/hpc2hdd/home/dsaa2012_058/nlp/Llama-2-7B_Lora/.cache/modelscope/shakechen-Llama-2-7b"
output_path = "/hpc2hdd/home/dsaa2012_058/nlp/Llama-2-7B_Lora/llama2-7b-hf"
model_size = "7B"

# 构建命令列表
# 注意：这里使用了 sys.executable，确保使用当前 Python 环境来运行模块
cmd = [
    sys.executable, 
    "-m", 
    "transformers.models.llama.convert_llama_weights_to_hf",
    "--input_dir", input_path,
    "--model_size", model_size,
    "--output_dir", output_path
]

print(f"🚀 正在开始转换...\n输入目录: {input_path}\n输出目录: {output_path}")

try:
    # 执行命令
    # check=True 表示如果命令报错（返回非0状态码），Python也会抛出异常
    subprocess.run(cmd, check=True)
    print("✅ 转换成功完成！")
except subprocess.CalledProcessError as e:
    print(f"❌ 转换失败，错误代码: {e}")
except FileNotFoundError:
    print("❌ 错误：找不到转换脚本，请确认 transformers 库是否正确安装。")