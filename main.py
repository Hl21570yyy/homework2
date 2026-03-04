import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import cv2
import torch
import torchvision
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split
# 设置随机种子
np.random.seed(42)

# ==================== 1. 数据准备 ====================
def load_cifar10():
    """加载CIFAR10数据集"""
    # 使用PyTorch加载数据
    transform = transforms.Compose([transforms.ToTensor()])
    
    # 下载并加载训练集
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                            download=True, transform=transform)
    
    # 下载并加载测试集
    testset = torchvision.datasets.CIFAR10(root='./data', train=False,
                                           download=True, transform=transform)
    
    # 转换为numpy数组
    X_train = trainset.data  # (50000, 32, 32, 3)
    y_train = np.array(trainset.targets)
    X_test = testset.data    # (10000, 32, 32, 3)
    y_test = np.array(testset.targets)
    
    return X_train, y_train, X_test, y_test

X_train, y_train, X_test, y_test = load_cifar10()

# 划分验证集（推荐使用这种方式）
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train,
    test_size=0.1,       # 验证集占比
    random_state=42,     # 固定随机种子
    stratify=y_train     # 保持类别比例
)

print(f"训练集大小: {X_train.shape}")
print(f"验证集大小: {X_val.shape}")
print(f"测试集大小: {X_test.shape}")
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
               'dog', 'frog', 'horse', 'ship', 'truck']
# ==================== 2. 数据可视化 ====================
def visualize_samples(X, y, class_names, num_samples=10):
    """可视化数据样本"""
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.ravel()
    
    for i in range(num_samples):
        idx = np.random.randint(len(X))
        axes[i].imshow(X[idx])
        axes[i].set_title(f"{class_names[y[idx]]}")
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('sample_images.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_class_distribution(y, title):
    """绘制类别分布"""
    plt.figure(figsize=(10, 5))
    unique, counts = np.unique(y, return_counts=True)
    plt.bar([class_names[i] for i in unique], counts)
    plt.xlabel('类别')
    plt.ylabel('样本数量')
    plt.title(title)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'{title}.png', dpi=300, bbox_inches='tight')
    plt.show()

# 可视化样本
print("\n可视化样本图像...")
visualize_samples(X_train, y_train, class_names)

# 可视化类别分布
plot_class_distribution(y_train, '训练集类别分布')
# ==================== 3. 特征提取 ====================
def flatten_images(X):
    """将图像展平为一维向量"""
    return X.reshape(X.shape[0], -1)

def extract_edge_features(X):
    """提取边缘特征"""
    edges = []
    for img in X:
        # 转换为灰度图
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        # Canny边缘检测
        edge = cv2.Canny(gray, 50, 150)
        edges.append(edge.flatten())
    return np.array(edges)

def data_whitening(X):
    """数据白化"""
    # 中心化
    mean = np.mean(X, axis=0)
    X_centered = X - mean
    
    # 计算协方差矩阵
    cov = np.cov(X_centered.T)
    
    # 特征值分解
    eigenvalues, eigenvectors = np.linalg.eig(cov)
    
    # 白化变换
    epsilon = 1e-5  # 防止除零
    whitening_matrix = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues + epsilon)) @ eigenvectors.T
    X_whitened = X_centered @ whitening_matrix
    
    return X_whitened

def l2_normalize(X):
    """L2归一化"""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1  # 避免除零
    return X / norms

# 准备不同的特征
print("\n提取特征...")

# 原始像素特征
X_train_flat = flatten_images(X_train)
X_val_flat = flatten_images(X_val)
X_test_flat = flatten_images(X_test)

# 归一化到[0, 1]
X_train_norm = X_train_flat / 255.0
X_val_norm = X_val_flat / 255.0
X_test_norm = X_test_flat / 255.0

# L2归一化
X_train_l2 = l2_normalize(X_train_norm)
X_val_l2 = l2_normalize(X_val_norm)
X_test_l2 = l2_normalize(X_test_norm)

# 边缘特征
print("提取边缘特征...")
X_train_edge = extract_edge_features(X_train) / 255.0
X_val_edge = extract_edge_features(X_val) / 255.0
X_test_edge = extract_edge_features(X_test) / 255.0

print(f"原始特征维度: {X_train_norm.shape}")
print(f"边缘特征维度: {X_train_edge.shape}")
# ==================== 4. KNN分类器 ====================
def train_and_evaluate_knn(X_train, y_train, X_test, y_test, k_values=[1, 3, 5, 7, 9]):
    """训练和评估KNN分类器"""
    results = {}
    
    for k in k_values:
        print(f"训练 KNN (k={k})...")
        knn = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
        knn.fit(X_train, y_train)
        
        # 预测
        y_pred = knn.predict(X_test)
        
        # 计算准确率
        acc = accuracy_score(y_test, y_pred)
        results[k] = {
            'accuracy': acc,
            'predictions': y_pred
        }
        print(f"  k={k}, Accuracy: {acc:.4f}")
    
    return results

# 使用不同K值训练KNN
print("\n========== KNN分类器 ==========")
print("\n使用原始像素特征:")
knn_results = train_and_evaluate_knn(X_train_norm, y_train, X_test_norm, y_test)

# 绘制K值与准确率的关系
plt.figure(figsize=(10, 5))
k_values = list(knn_results.keys())
accuracies = [knn_results[k]['accuracy'] for k in k_values]
plt.plot(k_values, accuracies, marker='o', linewidth=2, markersize=8)
plt.xlabel('K值')
plt.ylabel('准确率')
plt.title('KNN: K值与准确率的关系')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('knn_k_values.png', dpi=300, bbox_inches='tight')
plt.show()
# ==================== 5. 线性分类器和SVM ====================
def train_linear_classifier(X_train, y_train, X_test, y_test):
    """训练线性分类器（逻辑回归）"""
    print("训练线性分类器...")
    clf = LogisticRegression(max_iter=1000, multi_class='ovr', n_jobs=-1)
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"  线性分类器准确率: {acc:.4f}")
    
    return clf, y_pred, acc

def train_svm(X_train, y_train, X_test, y_test, kernel='linear'):
    """训练SVM"""
    print(f"训练SVM (kernel={kernel})...")
    # 对于大数据集，使用线性SVM
    if kernel == 'linear':
        svm = SVC(kernel='linear', max_iter=1000)
    else:
        svm = SVC(kernel=kernel, max_iter=1000)
    
    # 使用子集训练（因为SVM较慢）
    subset_size = min(5000, len(X_train))
    indices = np.random.choice(len(X_train), subset_size, replace=False)
    
    svm.fit(X_train[indices], y_train[indices])
    
    y_pred = svm.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"  SVM准确率: {acc:.4f}")
    
    return svm, y_pred, acc

print("\n========== 线性分类器 ==========")
linear_clf, linear_pred, linear_acc = train_linear_classifier(
    X_train_norm, y_train, X_test_norm, y_test
)

print("\n========== SVM ==========")
svm_clf, svm_pred, svm_acc = train_svm(
    X_train_norm, y_train, X_test_norm, y_test
)
# ==================== 6. 方法比较 ====================

def plot_confusion_matrix(y_true, y_pred, class_names, title):
    """绘制混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('预测类别', fontsize=12)
    plt.ylabel('真实类别', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{title}_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()

def compare_methods(results_dict):
    """比较不同方法的性能"""
    methods = list(results_dict.keys())
    accuracies = list(results_dict.values())
    
    # 柱状图
    plt.figure(figsize=(12, 6))
    bars = plt.bar(methods, accuracies, color=['skyblue', 'lightcoral', 'lightgreen'])
    plt.xlabel('方法', fontsize=12)
    plt.ylabel('准确率', fontsize=12)
    plt.title('不同分类方法的性能比较', fontsize=14, fontweight='bold')
    plt.ylim([0, 1])
    
    # 在柱子上添加数值
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.4f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('method_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 创建结果表格
    print("\n结果汇总表:")
    print("=" * 40)
    print(f"{'方法':<20} {'准确率':<10}")
    print("=" * 40)
    for method, acc in results_dict.items():
        print(f"{method:<20} {acc:.4f}")
    print("=" * 40)

# 比较所有方法
best_k = max(knn_results, key=lambda k: knn_results[k]['accuracy'])
results = {
    f'KNN (k={best_k})': knn_results[best_k]['accuracy'],
    '线性分类器': linear_acc,
    'SVM': svm_acc
}

compare_methods(results)

# ==================== 绘制所有方法的混淆矩阵 ====================

print("\n" + "="*60)
print("绘制混淆矩阵")
print("="*60)

# 1. 绘制最佳KNN的混淆矩阵
print(f"\n 绘制最佳KNN (k={best_k}) 的混淆矩阵...")
plot_confusion_matrix(y_test, knn_results[best_k]['predictions'], 
                     class_names, f'KNN_k{best_k}')

# 2. 绘制线性分类器的混淆矩阵
print("\n 绘制线性分类器的混淆矩阵...")
plot_confusion_matrix(y_test, linear_pred, class_names, 'Linear_Classifier')

# 3. ✅ 绘制SVM的混淆矩阵
print("\n绘制SVM的混淆矩阵...")
plot_confusion_matrix(y_test, svm_pred, class_names, 'SVM')

print("\n✅ 所有混淆矩阵已生成！")
# ==================== 7. 使用改进技术（完整版）====================
print("\n========== 使用改进技术（完整版）==========")

all_results = {}

# ========== KNN的所有组合 ==========
print("\n【KNN的所有组合】")

# 1. KNN + 原始像素（baseline）
print("\n1. KNN + 原始像素")
knn_baseline = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
knn_baseline.fit(X_train_norm, y_train)
acc_knn_baseline = accuracy_score(y_test, knn_baseline.predict(X_test_norm))
all_results['KNN + 原始像素'] = acc_knn_baseline
print(f"   准确率: {acc_knn_baseline:.4f}")

# 2. KNN + L2归一化
print("\n2. KNN + L2归一化")
knn_l2 = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
knn_l2.fit(X_train_l2, y_train)
acc_knn_l2 = accuracy_score(y_test, knn_l2.predict(X_test_l2))
all_results['KNN + L2归一化'] = acc_knn_l2
print(f"   准确率: {acc_knn_l2:.4f}")

# 3. KNN + 边缘特征
print("\n3. KNN + 边缘特征")
knn_edge = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
knn_edge.fit(X_train_edge, y_train)
acc_knn_edge = accuracy_score(y_test, knn_edge.predict(X_test_edge))
all_results['KNN + 边缘特征'] = acc_knn_edge
print(f"   准确率: {acc_knn_edge:.4f}")

# 4. KNN + 边缘特征 + L2归一化
print("\n4. KNN + 边缘特征 + L2归一化")
X_train_edge_l2 = l2_normalize(X_train_edge)
X_test_edge_l2 = l2_normalize(X_test_edge)
knn_edge_l2 = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
knn_edge_l2.fit(X_train_edge_l2, y_train)
acc_knn_edge_l2 = accuracy_score(y_test, knn_edge_l2.predict(X_test_edge_l2))
all_results['KNN + 边缘 + L2'] = acc_knn_edge_l2
print(f"   准确率: {acc_knn_edge_l2:.4f}")

# ========== 线性分类器的所有组合 ==========
print("\n【线性分类器的所有组合】")

# 1. 线性分类器 + 原始像素（baseline）
print("\n1. 线性分类器 + 原始像素")
linear_baseline = LogisticRegression(max_iter=1000, multi_class='ovr', n_jobs=-1)
linear_baseline.fit(X_train_norm, y_train)
acc_linear_baseline = accuracy_score(y_test, linear_baseline.predict(X_test_norm))
all_results['线性分类器 + 原始像素'] = acc_linear_baseline
print(f"   准确率: {acc_linear_baseline:.4f}")

# 2. 线性分类器 + L2归一化
print("\n2. 线性分类器 + L2归一化")
linear_l2 = LogisticRegression(max_iter=1000, multi_class='ovr', n_jobs=-1)
linear_l2.fit(X_train_l2, y_train)
acc_linear_l2 = accuracy_score(y_test, linear_l2.predict(X_test_l2))
all_results['线性分类器 + L2'] = acc_linear_l2
print(f"   准确率: {acc_linear_l2:.4f}")

# 3. 线性分类器 + 边缘特征
print("\n3. 线性分类器 + 边缘特征")
linear_edge = LogisticRegression(max_iter=1000, multi_class='ovr', n_jobs=-1)
linear_edge.fit(X_train_edge, y_train)
acc_linear_edge = accuracy_score(y_test, linear_edge.predict(X_test_edge))
all_results['线性分类器 + 边缘'] = acc_linear_edge
print(f"   准确率: {acc_linear_edge:.4f}")

# 4. ✅ 线性分类器 + 边缘特征 + L2归一化（之前漏掉了！）
print("\n4. 线性分类器 + 边缘特征 + L2归一化")
linear_edge_l2 = LogisticRegression(max_iter=1000, multi_class='ovr', n_jobs=-1)
linear_edge_l2.fit(X_train_edge_l2, y_train)
acc_linear_edge_l2 = accuracy_score(y_test, linear_edge_l2.predict(X_test_edge_l2))
all_results['线性分类器 + 边缘 + L2'] = acc_linear_edge_l2
print(f"   准确率: {acc_linear_edge_l2:.4f}")

# ========== SVM的所有组合 ==========
print("\n【SVM的所有组合】")

# 使用训练集子集（SVM训练较慢）
subset_size = min(5000, len(X_train))
train_indices = np.random.choice(len(X_train), subset_size, replace=False)

# 1. SVM + 原始像素（baseline）
print("\n1. SVM + 原始像素")
svm_baseline = SVC(kernel='linear', max_iter=1000)
svm_baseline.fit(X_train_norm[train_indices], y_train[train_indices])
acc_svm_baseline = accuracy_score(y_test, svm_baseline.predict(X_test_norm))
all_results['SVM + 原始像素'] = acc_svm_baseline
print(f"   准确率: {acc_svm_baseline:.4f}")

# 2. ✅ SVM + L2归一化（之前漏掉了！）
print("\n2. SVM + L2归一化")
svm_l2 = SVC(kernel='linear', max_iter=1000)
svm_l2.fit(X_train_l2[train_indices], y_train[train_indices])
acc_svm_l2 = accuracy_score(y_test, svm_l2.predict(X_test_l2))
all_results['SVM + L2'] = acc_svm_l2
print(f"   准确率: {acc_svm_l2:.4f}")

# 3. ✅ SVM + 边缘特征（之前漏掉了！）
print("\n3. SVM + 边缘特征")
svm_edge = SVC(kernel='linear', max_iter=1000)
svm_edge.fit(X_train_edge[train_indices], y_train[train_indices])
acc_svm_edge = accuracy_score(y_test, svm_edge.predict(X_test_edge))
all_results['SVM + 边缘'] = acc_svm_edge
print(f"   准确率: {acc_svm_edge:.4f}")

# 4. ✅ SVM + 边缘特征 + L2归一化（之前漏掉了！）
print("\n4. SVM + 边缘特征 + L2归一化")
svm_edge_l2 = SVC(kernel='linear', max_iter=1000)
svm_edge_l2.fit(X_train_edge_l2[train_indices], y_train[train_indices])
acc_svm_edge_l2 = accuracy_score(y_test, svm_edge_l2.predict(X_test_edge_l2))
all_results['SVM + 边缘 + L2'] = acc_svm_edge_l2
print(f"   准确率: {acc_svm_edge_l2:.4f}")

# ========== 综合所有结果 ==========
print("\n" + "="*70)
print("所有方法的完整结果")
print("="*70)

# 创建完整的结果DataFrame
import pandas as pd

results_data = []
for method, acc in all_results.items():
    # 解析方法类型
    if 'KNN' in method:
        classifier = 'KNN'
    elif 'SVM' in method:
        classifier = 'SVM'
    else:
        classifier = '线性分类器'
    
    # 解析特征类型
    if '边缘' in method and 'L2' in method:
        features = '边缘特征 + L2归一化'
    elif '边缘' in method:
        features = '边缘特征'
    elif 'L2' in method:
        'L2归一化'
    else:
        features = '原始像素'
    
    results_data.append({
        '分类器': classifier,
        '特征处理': features,
        '完整方法': method,
        '准确率': acc,
        '百分比': f"{acc*100:.2f}%"
    })

df_results = pd.DataFrame(results_data)
df_results = df_results.sort_values('准确率', ascending=False).reset_index(drop=True)
df_results.insert(0, '排名', range(1, len(df_results) + 1))

print(df_results.to_string(index=False))

# 保存结果
df_results.to_csv('完整实验结果.csv', index=False, encoding='utf-8-sig')
print("\n✓ 结果已保存到: 完整实验结果.csv")

# ========== 分组统计 ==========
print("\n" + "="*70)
print("分组统计分析")
print("="*70)

# 按分类器分组
print("\n【按分类器分组】")
for classifier in ['KNN', '线性分类器', 'SVM']:
    subset = df_results[df_results['分类器'] == classifier]
    if not subset.empty:
        avg_acc = subset['准确率'].mean()
        max_acc = subset['准确率'].max()
        min_acc = subset['准确率'].min()
        print(f"\n{classifier}:")
        print(f"  平均准确率: {avg_acc:.4f} ({avg_acc*100:.2f}%)")
        print(f"  最高准确率: {max_acc:.4f} ({max_acc*100:.2f}%)")
        print(f"  最低准确率: {min_acc:.4f} ({min_acc*100:.2f}%)")
        print(f"  提升幅度: {(max_acc - min_acc):.4f} ({(max_acc - min_acc)*100:.2f}%)")

# 按特征处理分组
print("\n【按特征处理方法分组】")
feature_types = ['原始像素', 'L2归一化', '边缘特征', '边缘特征 + L2归一化']
for features in feature_types:
    subset = df_results[df_results['特征处理'] == features]
    if not subset.empty:
        avg_acc = subset['准确率'].mean()
        print(f"\n{features}:")
        print(f"  平均准确率: {avg_acc:.4f} ({avg_acc*100:.2f}%)")
        print(f"  使用该特征的方法数: {len(subset)}")

# ========== 可视化对比（完整版）==========
# 1. 总体排名图
plt.figure(figsize=(16, 8))
colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(df_results)))
bars = plt.barh(range(len(df_results)), df_results['准确率'].values, color=colors, edgecolor='black')

plt.yticks(range(len(df_results)), df_results['完整方法'].values)
plt.xlabel('准确率', fontsize=12)
plt.title('所有方法完整排名', fontsize=14, fontweight='bold')
plt.xlim([0, df_results['准确率'].max() * 1.1])
plt.grid(axis='x', alpha=0.3, linestyle='--')

# 添加数值标签
for i, (bar, acc) in enumerate(zip(bars, df_results['准确率'].values)):
    width = bar.get_width()
    plt.text(width, bar.get_y() + bar.get_height()/2.,
            f' {acc:.4f} ({acc*100:.1f}%)',
            ha='left', va='center', fontsize=9)

plt.tight_layout()
plt.savefig('完整方法排名.png', dpi=300, bbox_inches='tight')
plt.show()

# 2. 按分类器分组的对比图
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for idx, classifier in enumerate(['KNN', '线性分类器', 'SVM']):
    subset = df_results[df_results['分类器'] == classifier]
    
    axes[idx].barh(range(len(subset)), subset['准确率'].values, 
                   color=plt.cm.Set3(np.linspace(0, 1, len(subset))))
    axes[idx].set_yticks(range(len(subset)))
    axes[idx].set_yticklabels(subset['特征处理'].values, fontsize=9)
    axes[idx].set_xlabel('准确率', fontsize=10)
    axes[idx].set_title(f'{classifier}', fontsize=12, fontweight='bold')
    axes[idx].set_xlim([0, 1])
    axes[idx].grid(axis='x', alpha=0.3)
    
    # 添加数值
    for i, acc in enumerate(subset['准确率'].values):
        axes[idx].text(acc, i, f' {acc:.3f}', 
                      ha='left', va='center', fontsize=9)

plt.tight_layout()
plt.savefig('分类器对比.png', dpi=300, bbox_inches='tight')
plt.show()

# 3. 特征处理效果对比
plt.figure(figsize=(14, 6))

classifiers = ['KNN', '线性分类器', 'SVM']
features_list = ['原始像素', 'L2归一化', '边缘特征', '边缘特征 + L2归一化']

x = np.arange(len(features_list))
width = 0.25

for i, classifier in enumerate(classifiers):
    accs = []
    for features in features_list:
        subset = df_results[
            (df_results['分类器'] == classifier) & 
            (df_results['特征处理'] == features)
        ]
        accs.append(subset['准确率'].values[0] if not subset.empty else 0)
    
    plt.bar(x + i*width, accs, width, label=classifier, alpha=0.8)

plt.xlabel('特征处理方法', fontsize=12)
plt.ylabel('准确率', fontsize=12)
plt.title('不同特征处理方法对各分类器的影响', fontsize=14, fontweight='bold')
plt.xticks(x + width, features_list, rotation=15, ha='right')
plt.legend()
plt.ylim([0, 1])
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('特征处理效果对比.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n" + "="*70)
print("✅ 完整实验已完成！")
print("="*70)
print("\n生成的文件:")
print("  📊 完整实验结果.csv")
print("  📈 完整方法排名.png")
print("  📊 分类器对比.png")
print("  📈 特征处理效果对比.png")
