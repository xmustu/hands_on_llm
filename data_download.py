import os
from datasets import load_dataset
import tqdm

def download():
    dataset_name = "stevez80/Sci-Fi-Books-gutenberg"
    output_file = "data/scifi_books.txt"

    if os.path.exists(output_file):
        print(f"文件 '{output_file}' 已存在，跳过下载。")
        print(f"如果需要重新下载，请先删除该文件。")
    else:
        print(f"文件 '{output_file}' 不存在，开始下载数据集: {dataset_name} ...")

        try:
            # 加载数据集
            dataset = load_dataset(dataset_name, split="train")
            print(f"数据集加载成功，包含 {len(dataset)} 条记录。")
            print(f"正在将 'Text' 列提取并保存为 '{output_file}' ...")
            
            
            with open(output_file, 'w', encoding='utf-8') as f:
                
                for item in tqdm.tqdm(dataset):
                    
                    title = item.get("title", "Unknown Title")
                    text = item.get("text", "")
                    
                    if text:
                        
                        f.write(f"\n\n--- START OF BOOK: {title} ---\n\n")
                        f.write(text)
            print(f"Done! Saved to {output_file}")
            
        except Exception as e:
            print(f"Error: {e}")

if __name__== "__main__":
    download()
    