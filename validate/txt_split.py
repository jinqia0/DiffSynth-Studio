import os
import argparse

def split_txt_file(input_file, num_parts, output_dir):
    # 检查输入文件是否存在
    if not os.path.isfile(input_file):
        print(f"Error: The file {input_file} does not exist.")
        return
    
    # 创建输出目录（如果不存在）
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 读取文件内容
    with open(input_file, 'r', encoding='utf-8') as file:
        lines = file.readlines()

    # 计算每份的行数
    total_lines = len(lines)
    lines_per_part = total_lines // num_parts
    remainder = total_lines % num_parts

    # 分割文件并保存
    start_line = 0
    for i in range(num_parts):
        # 计算当前份的行数，处理余数
        end_line = start_line + lines_per_part + (1 if i < remainder else 0)
        
        # 获取当前部分的行
        part_lines = lines[start_line:end_line]

        # 写入当前部分文件
        part_file = os.path.join(output_dir, f"part_{i}.txt")
        with open(part_file, 'w', encoding='utf-8') as part:
            part.writelines(part_lines)
        
        # 更新起始行
        start_line = end_line

    print(f"File successfully split into {num_parts} parts in '{output_dir}'.")

# 主程序
if __name__ == "__main__":
    # 设置命令行参数
    parser = argparse.ArgumentParser(description="Split a txt file into parts.")
    parser.add_argument('-i', '--input_file', type=str, required=True, help="Path to the input txt file.")
    parser.add_argument('-n', '--num_parts', type=int, required=True, help="Number of parts to split the file into.")
    parser.add_argument('-o', '--output_dir', type=str, required=True, help="Directory to save the split files.")

    # 解析命令行参数
    args = parser.parse_args()

    # 调用分割文件的函数
    split_txt_file(args.input_file, args.num_parts, args.output_dir)
