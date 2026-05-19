import os
import random
import re
from collections import Counter

# 数据集列表
DATASETS = ['camel', 'jedit', 'lucene', 'poi', 'synapse', 'xalan', 'xerces']

def load_samples(filename):
    """加载样本"""
    samples = []
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            samples.append(line.strip())
    return samples

def save_samples(samples, filename):
    """保存样本"""
    with open(filename, 'w', encoding='utf-8') as f:
        for sample in samples:
            f.write(sample + '\n')

def extract_parts(line):
    """提取样本的各个部分"""
    parts = line.strip().split('<CODESPLIT>')
    if len(parts) < 4:
        return None, None, None, None
    return parts[0], parts[1], parts[2], parts[3]

def combine_parts(label, desc, lang, code):
    """组合样本的各个部分"""
    return f"{label}<CODESPLIT>{desc}<CODESPLIT>{lang}<CODESPLIT>{code}"

def augment_code_syntax(code):
    """通过语法变换增强代码"""
    augmented_codes = []
    
    # 1. 变量名替换
    var_pattern = r'\b([a-zA-Z_][a-zA-Z0-9_]*)\b'
    variables = re.findall(var_pattern, code)
    if variables:
        # 选择一些变量进行替换
        vars_to_replace = random.sample(variables, min(3, len(variables)))
        for var in vars_to_replace:
            new_var = f"var_{random.randint(1000, 9999)}"
            new_code = re.sub(r'\b' + re.escape(var) + r'\b', new_var, code)
            if new_code != code:
                augmented_codes.append(new_code)
    
    # 2. 空格和换行符调整
    # 添加额外的空格
    new_code = re.sub(r'(\w)(\w)', r'\1 \2', code, count=random.randint(1, 3))
    if new_code != code:
        augmented_codes.append(new_code)
    
    # 3. 注释调整
    # 添加或删除注释
    if '//' in code:
        new_code = re.sub(r'//.*$', '', code, flags=re.MULTILINE)
        if new_code != code:
            augmented_codes.append(new_code)
    else:
        # 添加简单注释
        lines = code.split('\n')
        if lines:
            comment_line = random.randint(0, len(lines)-1)
            lines[comment_line] = f"// TODO: {random.choice(['fix', 'improve', 'optimize'])} this\n" + lines[comment_line]
            new_code = '\n'.join(lines)
            augmented_codes.append(new_code)
    
    return augmented_codes

def augment_description(desc):
    """通过描述变换增强描述"""
    augmented_descs = []
    
    # 1. 同义词替换
    synonyms = {
        'bug': ['issue', 'problem', 'defect', 'error'],
        'fix': ['resolve', 'correct', 'repair', 'solve'],
        'add': ['include', 'insert', 'append', 'create'],
        'remove': ['delete', 'eliminate', 'clear', 'drop'],
        'update': ['modify', 'change', 'alter', 'adjust'],
        'get': ['retrieve', 'fetch', 'obtain', 'extract'],
        'set': ['assign', 'configure', 'establish', 'define']
    }
    
    for word, syns in synonyms.items():
        if word in desc.lower():
            for syn in syns:
                new_desc = re.sub(r'\b' + re.escape(word) + r'\b', syn, desc, flags=re.IGNORECASE)
                if new_desc != desc:
                    augmented_descs.append(new_desc)
    
    # 2. 添加修饰词
    modifiers = ['properly', 'correctly', 'efficiently', 'safely', 'quickly']
    for modifier in modifiers:
        if modifier not in desc.lower():
            # 在句子开头添加修饰词
            new_desc = f"{modifier} {desc}"
            augmented_descs.append(new_desc)
    
    return augmented_descs

def augment_sample(sample, augmentation_factor=3):
    """对单个样本进行增强"""
    augmented_samples = [sample]  # 保留原始样本
    
    label, desc, lang, code = extract_parts(sample)
    if not all([label, desc, lang, code]):
        return augmented_samples
    
    # 代码增强
    code_augmentations = augment_code_syntax(code)
    for aug_code in code_augmentations[:augmentation_factor]:
        new_sample = combine_parts(label, desc, lang, aug_code)
        augmented_samples.append(new_sample)
    
    # 描述增强
    desc_augmentations = augment_description(desc)
    for aug_desc in desc_augmentations[:augmentation_factor]:
        new_sample = combine_parts(label, aug_desc, lang, code)
        augmented_samples.append(new_sample)
    
    # 组合增强（代码+描述）
    if code_augmentations and desc_augmentations:
        for i in range(min(2, len(code_augmentations), len(desc_augmentations))):
            new_sample = combine_parts(label, desc_augmentations[i], lang, code_augmentations[i])
            augmented_samples.append(new_sample)
    
    return list(set(augmented_samples))  # 去重

def balance_with_augmentation(pos_samples, neg_samples, target_ratio=1.0, min_samples=100):
    """通过数据增强平衡数据集"""
    print(f"原始正样本数: {len(pos_samples)}")
    print(f"原始负样本数: {len(neg_samples)}")
    
    # 计算目标样本数
    target_count = max(min_samples, max(len(pos_samples), len(neg_samples)))
    
    # 确定需要增强的样本
    if len(pos_samples) < target_count:
        needed_pos = target_count - len(pos_samples)
        print(f"需要为正样本生成 {needed_pos} 个增强样本")
        
        # 对正样本进行增强
        augmented_pos = []
        for sample in pos_samples:
            augmented = augment_sample(sample, augmentation_factor=5)
            augmented_pos.extend(augmented)
        
        # 随机选择需要的数量
        if len(augmented_pos) >= needed_pos:
            selected_augmented = random.sample(augmented_pos, needed_pos)
            pos_samples.extend(selected_augmented)
        else:
            pos_samples.extend(augmented_pos)
    
    if len(neg_samples) < target_count:
        needed_neg = target_count - len(neg_samples)
        print(f"需要为负样本生成 {needed_neg} 个增强样本")
        
        # 对负样本进行增强
        augmented_neg = []
        for sample in neg_samples:
            augmented = augment_sample(sample, augmentation_factor=5)
            augmented_neg.extend(augmented)
        
        # 随机选择需要的数量
        if len(augmented_neg) >= needed_neg:
            selected_augmented = random.sample(augmented_neg, needed_neg)
            neg_samples.extend(selected_augmented)
        else:
            neg_samples.extend(augmented_neg)
    
    # 最终平衡
    final_count = min(len(pos_samples), len(neg_samples))
    balanced_pos = random.sample(pos_samples, final_count)
    balanced_neg = random.sample(neg_samples, final_count)
    
    print(f"增强后正样本数: {len(balanced_pos)}")
    print(f"增强后负样本数: {len(balanced_neg)}")
    print(f"总样本数: {len(balanced_pos) + len(balanced_neg)}")
    
    return balanced_pos + balanced_neg

def process_dataset_augmentation(dataset_name):
    """处理单个数据集的数据增强"""
    print(f"\n{'='*60}")
    print(f"开始数据增强: {dataset_name}")
    print(f"{'='*60}")
    
    # 文件路径
    base_dir = 'codesearch/go_buggy_keyword'
    train_file = f'{base_dir}/{dataset_name}-train-balanced-balanced.txt'
    
    # 检查文件是否存在
    if not os.path.exists(train_file):
        print(f"警告: 训练文件不存在: {train_file}")
        return
    
    # 加载样本
    samples = load_samples(train_file)
    print(f"原始样本数: {len(samples)}")
    
    # 分离正负样本
    pos_samples = []
    neg_samples = []
    
    for sample in samples:
        parts = sample.strip().split('<CODESPLIT>')
        if len(parts) >= 1:
            label = parts[0]
            if label == '1':
                pos_samples.append(sample)
            elif label == '0':
                neg_samples.append(sample)
    
    print(f"原始正样本数: {len(pos_samples)}")
    print(f"原始负样本数: {len(neg_samples)}")
    
    # 设置最小样本数阈值
    min_samples_threshold = {
        'jedit': 50,    # jedit样本太少，设置较低阈值
        'lucene': 100,  # lucene样本较少
        'poi': 150,     # poi样本适中
        'camel': 200,   # camel样本较多
        'synapse': 200, # synapse样本较多
        'xalan': 200,   # xalan样本较多
        'xerces': 150   # xerces样本适中
    }
    
    min_samples = min_samples_threshold.get(dataset_name, 100)
    
    # 如果样本数量不足，进行数据增强
    if len(pos_samples) + len(neg_samples) < min_samples * 2:
        print(f"样本数量不足，进行数据增强...")
        augmented_samples = balance_with_augmentation(pos_samples, neg_samples, min_samples=min_samples)
        
        # 保存增强后的数据集
        output_file = f'{base_dir}/{dataset_name}-train-augmented.txt'
        save_samples(augmented_samples, output_file)
        print(f"增强数据集已保存为: {output_file}")
        
        # 检查增强后的分布
        pos_count = sum(1 for s in augmented_samples if s.split('<CODESPLIT>')[0] == '1')
        neg_count = sum(1 for s in augmented_samples if s.split('<CODESPLIT>')[0] == '0')
        print(f"增强后正样本数: {pos_count}")
        print(f"增强后负样本数: {neg_count}")
        print(f"增强后正负比例: {pos_count/neg_count:.2f}:1")
    else:
        print(f"样本数量充足，无需增强")

def main():
    """主函数：对所有数据集进行数据增强"""
    print("开始数据增强...")
    print("处理的数据集:", DATASETS)
    
    # 设置随机种子确保结果可重现
    random.seed(42)
    
    # 处理每个数据集
    for dataset_name in DATASETS:
        try:
            process_dataset_augmentation(dataset_name)
        except Exception as e:
            print(f"处理数据集 {dataset_name} 时出错: {e}")
            continue
    
    print(f"\n{'='*60}")
    print("所有数据集数据增强完成！")
    print(f"{'='*60}")

if __name__ == '__main__':
    main() 