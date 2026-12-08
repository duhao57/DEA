# coding:UTF-8
# 导入要用的包
import os
import time
import numpy as np
import random
import xlrd
import xlwt
from sklearn import preprocessing
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.model_selection import cross_val_score, KFold
from sklearn.neighbors import KNeighborsClassifier
from xlutils.copy import copy

# 计算适应值函数,返回准确率的负数
def callFitness(xMatrix, X):
    xIndex = []
    for j in range(len(X)):
        if (X[j] >= 0.6):
            xIndex.append(j)
    if (len(xIndex) == 0):
        return -1
    else:
        Xtest = feat[:, xIndex]
        clf = KNeighborsClassifier(n_neighbors=5, algorithm='auto', metric='manhattan', n_jobs=-1)
        kf = KFold(n_splits=5, shuffle=True)
        fitness = cross_val_score(clf, Xtest, label, cv=kf, n_jobs=-1).mean()
        return -fitness

def reliefF_feature_ranking(feature_matrix, class_labels, **hyperparameters):
    """
    实现ReliefF特征选择算法，计算每个特征的区分能力得分
    得分越高表示该特征对类别区分的贡献越大

    Parameters
    ----------
    feature_matrix : numpy.ndarray, shape (n_samples, n_features)
        输入的特征数据矩阵，每行代表一个样本，每列代表一个特征

    class_labels : numpy.ndarray, shape (n_samples,)
        输入样本对应的类别标签数组

    hyperparameters : dict
        ReliefF算法的超参数字典：
        - n_neighbors : int
            用于计算得分的近邻样本数量（默认值：5）

    Returns
    -------
    feature_scores : numpy.ndarray, shape (n_features,)
        每个特征对应的ReliefF得分数组

    References
    ----------
    Robnik-Sikonja, M., & Kononenko, I. (2003). Theoretical and empirical analysis
    of ReliefF and RReliefF. Machine Learning, 53(1-2), 23-69.

    Zhao, Z., & Liu, H. (2013). On similarity preserving feature selection.
    IEEE Transactions on Knowledge and Data Engineering, 25(3), 619-632.
    """
    # 解析超参数，设置默认近邻数
    n_neighbors = hyperparameters.get("n_neighbors", 5)

    # 获取数据集基本维度信息
    n_samples, n_features = feature_matrix.shape

    # 计算样本间的曼哈顿距离矩阵
    distance_matrix = pairwise_distances(feature_matrix, metric='manhattan')

    # 初始化特征得分数组
    feature_scores = np.zeros(n_features)

    # 遍历每个样本作为基准样本更新特征得分
    for base_idx in range(n_samples):
        # 初始化近邻命中（同类近邻）和近邻错失（异类近邻）存储结构
        nearest_hits = []
        nearest_misses = {}

        # 获取当前基准样本的特征向量和类别标签
        base_features = feature_matrix[base_idx, :]
        base_class = class_labels[base_idx]

        # 获取所有唯一类别标签
        unique_classes = np.unique(class_labels).tolist()

        # 初始化各类别近邻收集完成标志
        collection_complete = {label: False for label in unique_classes}

        # 移除基准样本自身类别，准备处理异类样本
        unique_classes.remove(base_class)

        # 计算各类别的先验概率权重
        class_priors = {}
        base_class_prior = np.sum(class_labels == base_class) / n_samples

        for other_class in unique_classes:
            other_class_prior = np.sum(class_labels == other_class) / n_samples
            class_priors[other_class] = other_class_prior / (1 - base_class_prior)
            nearest_misses[other_class] = []

        # 构造距离-索引-类别三元组并按距离升序排序
        distance_triplets = []
        # 将自身距离设为最大值，避免选为近邻
        distance_matrix[base_idx, base_idx] = np.max(distance_matrix[base_idx, :])

        for sample_idx in range(n_samples):
            distance_triplets.append([
                distance_matrix[base_idx, sample_idx],
                sample_idx,
                class_labels[sample_idx]
            ])

        # 按样本间距离从小到大排序
        distance_triplets.sort(key=lambda x: x[0])

        # 收集k个最近的同类和异类近邻
        for triplet in distance_triplets:
            dist, sample_idx, sample_class = triplet

            if sample_class == base_class:
                # 收集同类近邻（近邻命中）
                if len(nearest_hits) < n_neighbors:
                    nearest_hits.append(sample_idx)
                else:
                    collection_complete[base_class] = True
            else:
                # 收集各类别的异类近邻（近邻错失）
                if len(nearest_misses[sample_class]) < n_neighbors:
                    nearest_misses[sample_class].append(sample_idx)
                else:
                    collection_complete[sample_class] = True

            # 检查是否所有类别都已收集到足够的近邻
            if all(collection_complete.values()):
                break

        # 计算同类近邻对特征得分的贡献（惩罚项）
        hit_contribution = np.zeros(n_features)
        for hit_idx in nearest_hits:
            hit_contribution += np.abs(base_features - feature_matrix[hit_idx, :])

        # 计算异类近邻对特征得分的贡献（奖励项）
        miss_contribution = np.zeros(n_features)
        for miss_class, miss_indices in nearest_misses.items():
            class_miss_contribution = np.zeros(n_features)
            for miss_idx in miss_indices:
                class_miss_contribution += np.abs(base_features - feature_matrix[miss_idx, :])
            miss_contribution += class_miss_contribution / (n_neighbors * class_priors[miss_class])

        # 更新全局特征得分
        feature_scores += miss_contribution
        feature_scores -= hit_contribution / n_neighbors

    return feature_scores


def select_top_features_by_percentage(feature_scores, selection_percentage=0.05):
    """
    根据特征得分按指定百分比选择排名最高的特征索引
    特征得分越高表示该特征对类别区分的贡献越大，排名越靠前
    """
    flattened_scores = feature_scores.flatten()
    n_selected_features = int(selection_percentage * len(flattened_scores))
    sorted_feature_indices = np.argsort(-flattened_scores)
    top_feature_indices = sorted_feature_indices[:n_selected_features]
    return top_feature_indices

def popInitialization(NP,size):
    xPopulation=np.zeros((NP,size))  # 先初始化全0矩阵
    for i in range(NP):
        for j in range(size):
            # 用全局xMin/xMax生成范围内随机数
            xPopulation[i, j] = xMin + random.random() * (xMax - xMin)
    return xPopulation

def mutation_rr1(XTemp, F, NP, size):
    XMutationTmp = np.zeros((NP, size))
    for i in range(NP):

        r1, r2, r3 = np.random.choice(NP, 3, replace=False)

        XMutationTmp[i] = XTemp[r1] + F * (XTemp[r2] - XTemp[r3])
        for j in range(size):
            if (XMutationTmp[i, j] > 1):
                XMutationTmp[i, j] = 1
            if (XMutationTmp[i, j] < 0):
                XMutationTmp[i, j] = 0

    return XMutationTmp

# DE/rand/2
def mutation_rr2(XTemp, F, NP, size):
    XMutationTmp = np.zeros((NP, size))
    for i in range(NP):

        r1, r2, r3, r4, r5 = np.random.choice(NP, 5, replace=False)

        XMutationTmp[i] = XTemp[r1] + F * (XTemp[r2] - XTemp[r3]) + F * (XTemp[r4] - XTemp[r5])
        for j in range(size):
            if (XMutationTmp[i, j] > 1):
                XMutationTmp[i, j] = 1
            if (XMutationTmp[i, j] < 0):
                XMutationTmp[i, j] = 0

    return XMutationTmp

# DE/rand/3
def mutation_rr3(XTemp, F, NP, size):
    XMutationTmp = np.zeros((NP, size))

    for i in range(NP):

        r1, r2, r3, r4, r5, r6, r7 = np.random.choice(NP, 7, replace=False)

        XMutationTmp[i] = XTemp[r1] + F * (XTemp[r2] - XTemp[r3]) + F * (XTemp[r4] - XTemp[r5]) + \
                          F * (XTemp[r6] - XTemp[r7])

        for j in range(size):

            if (XMutationTmp[i, j] > 1):
                XMutationTmp[i, j] = 1
            if (XMutationTmp[i, j] < 0):
                XMutationTmp[i, j] = 0

    return XMutationTmp

# DE/CURRENT-TO-RAND/1
def mutation_ctr1(XTemp, F, NP, size):
    XMutationTmp = np.zeros((NP, size))
    for i in range(NP):

        r1, r2, r3 = np.random.choice(NP, 3, replace=False)

        XMutationTmp[i] = XTemp[i] + F * (XTemp[r1] - XTemp[i]) + F * (XTemp[r2] - XTemp[r3])
        for j in range(size):
            if (XMutationTmp[i, j] > 1):
                XMutationTmp[i, j] = 1
            if (XMutationTmp[i, j] < 0):
                XMutationTmp[i, j] = 0

    return XMutationTmp

#DE/current-to-best/1
def mutation_ctb1(XTemp, F, NP, size, global_best):
    XMutationTmp = np.zeros((NP, size))
    global_best = global_best.flatten()
    for i in range(NP):
        candidate_indices = [idx for idx in range(NP) if idx != i]
        r1, r2 = random.sample(candidate_indices, 2)
        X_r1 = XTemp[r1]
        X_r2 = XTemp[r2]
        V_i = XTemp[i] + F * (global_best - XTemp[i]) + F * (X_r1 - X_r2)
        for j in range(size):
            if V_i[j] > 1:
                V_i[j] = 1
            elif V_i[j] < 0:
                V_i[j] = 0
        XMutationTmp[i] = V_i

    return XMutationTmp

def mutation_NSDE(XTemp, F, NP, size):
    XMutationTmp = np.zeros((NP, size))
    for i in range(NP):
        r1, r2, r3 = np.random.choice(NP, 3, replace=False)
        difference = XTemp[r2] - XTemp[r3]
        if (random.random() < 0.5):
            XMutationTmp[i] = XTemp[r1] + difference * np.random.normal(loc=0.5, scale=0.5)
        else:
            XMutationTmp[i] = XTemp[r1] + difference * np.random.standard_cauchy()
        for j in range(size):
            if (XMutationTmp[i, j] > 1):
                XMutationTmp[i, j] = 1
            if (XMutationTmp[i, j] < 0):
                XMutationTmp[i, j] = 0
    return XMutationTmp

def mutation_TVDE(XTemp, F, NP, size, gen, maxGen, x_best, Freq=0.01):
    x_best = x_best.flatten()

    XMutationTmp = np.zeros((NP, size))
    g = gen + 1
    G = maxGen

    # 计算时间变化函数M_g、P_g、T_g
    M_g = (G - g + 1) / G
    P_g = 0.5 * (np.cos(2 * np.pi * Freq * g) + 1)
    T_g = 0.5 * (np.cos(2 * np.pi * Freq * g) * g / G + 1)

    # 计算自适应缩放因子F_g
    F_g = np.sqrt(0.5 * (1 - T_g) * (M_g + P_g))

    # 逐个体生成变异向量
    for i in range(NP):
        candidates = [idx for idx in range(NP) if idx != i]
        r1, r2 = random.sample(candidates, 2)
        b_i_g = M_g * P_g * XTemp[i] + (1 - M_g * P_g) * x_best
        v_i_g = b_i_g + F_g * (XTemp[r1] - XTemp[i]) + F_g * (XTemp[r2] - XTemp[i])
        for j in range(size):
            if v_i_g[j] > 1:
                v_i_g[j] = 1
            elif v_i_g[j] < 0:
                v_i_g[j] = 0

        XMutationTmp[i] = v_i_g

    return XMutationTmp

def crossover(XTemp, XMutationTmp, CR):
    m, n = XTemp.shape
    XCorssOverTmp = np.zeros((m, n))
    for i in range(m):
        for j in range(n):
            r = random.random()
            if (r <= CR):
                XCorssOverTmp[i, j] = XMutationTmp[i, j]
            else:
                XCorssOverTmp[i, j] = XTemp[i, j]
    return XCorssOverTmp


def survivorSelection(xPopulation, xCrossoverPop, fitnessVal):  # 父种群，子种群，适应度

    global flag
    global SC
    global best, bestVal, elite_pool, failed_elite_pool, failed_elite_size

    # 先求出子种群的适应度crossoverFitnessVal
    for i in range(NP):
        crossoverFitnessVal[i] = callFitness(xCrossoverPop, xCrossoverPop[i])  # 准确率的负数

    # 开始算子的主体
    for i in range(NP):

        # 若生成的试验向量优于父向量，则
        if (crossoverFitnessVal[i] < fitnessVal[i]):

            # 精英池更新：将当前进化成功的子个体加入精英池
            elite_candidate = (xPopulation[i], fitnessVal[i])
            elite_pool.append(elite_candidate)

            # 保持精英池容量，保留适应度最高（值最小）的个体
            if len(elite_pool) > elite_size:
                # 按适应度升序排序（适应度越小越优），保留前elite_size个
                elite_pool.sort(key=lambda x: x[1])
                elite_pool = elite_pool[:elite_size]

            # 用新生成的试验向量替换父向量
            xPopulation[i] = xCrossoverPop[i]
            fitnessVal[i] = crossoverFitnessVal[i]
            SC = 0
            flag = 0

            # best存储全局最优个体，bestVal存储全局最优个体的适应度
            if (fitnessVal[i] < bestVal):
                best = xPopulation[i].reshape(1, -1)
                bestVal = fitnessVal[i]

        else:  # 即试验向量不如父向量的情况，即可能开始停滞了

            SC = SC + 1
            # 将进化失败的试验向量加入进化失败精英池
            failed_candidate = (xCrossoverPop[i], crossoverFitnessVal[i])
            failed_elite_pool.append(failed_candidate)

            # 保持失败精英池容量，保留其中最优的个体（适应度最小的）
            if len(failed_elite_pool) > failed_elite_size:
                failed_elite_pool.sort(key=lambda x: x[1])
                failed_elite_pool = failed_elite_pool[:failed_elite_size]

            # 判断状态
            if (flag == 0 and SC > T1):
                # 从进化失败精英池中随机选择一个个体
                if len(failed_elite_pool) > 0:
                    # 随机选择一个失败精英个体
                    temp = np.random.randint(0, len(failed_elite_pool))
                    selected_individual = failed_elite_pool[temp][0]
                    # 计算动态权重w（进化前期当前个体占比高，后期失败精英个体占比高）
                    w = 0.6 - 0.5 * (gen / maxGen)
                    # 加权融合当前个体与失败精英个体
                    xPopulation[i] = w * xPopulation[i] + (1 - w) * selected_individual
                    # 边界约束（保持在[0,1]）
                    xPopulation[i] = np.clip(xPopulation[i], 0, 1).reshape(1, -1)
                    # 重新计算融合后的适应度
                    fitnessVal[i] = callFitness(xPopulation[i], xPopulation[i])
                SC = 0
                flag = 1

            if (flag == 1 and SC > T2):
                # 从精英池中随机选择个体
                if len(elite_pool) >= 2:
                    # 随机选择一个精英个体
                    temp = np.random.randint(0, len(elite_pool))
                    selected_individual = elite_pool[temp][0]  # 获取个体
                    xPopulation[i] = selected_individual
                    fitnessVal[i] = elite_pool[temp][1]  # 直接使用存储的适应度，避免重复计算
                elif len(elite_pool) == 1:
                    xPopulation[i] = elite_pool[0][0].reshape(1, -1)
                    fitnessVal[i] = elite_pool[0][1]
                SC = 0

    return xPopulation, fitnessVal


def write_excel_xls(path, value):
    index = len(value)  # 获取需要写入数据的行数，即对应代数的结果
    workbook = xlrd.open_workbook(path)  # 打开工作簿
    sheets = workbook.sheet_names()  # 获取工作簿中的所有表格
    worksheet = workbook.sheet_by_name(sheets[0])  # 获取工作簿中所有表格中的的第一个表格

    # 获取表格中已存在的数据的列数
    cols_old = worksheet.ncols
    new_workbook = copy(workbook)  # 将xlrd对象拷贝转化为xlwt对象
    new_worksheet = new_workbook.get_sheet(0)  # 获取转化后工作簿中的第一个表格
    for i in range(0, index):
        for j in range(0, len(value[i])):
            new_worksheet.write(i, j + cols_old, value[i][j])  # 追加写入数据，注意是从i+rows_old行开始写入
    new_workbook.save(path)  # 保存工作簿


if __name__ == '__main__':

    '''
    读入数据 
    '''
    target_dataset = "Arcene(200,10000,2).csv"

    # 项目根目录（脚本所在目录）
    project_root = os.path.dirname(os.path.abspath(__file__))
    # 数据集根目录
    datasetRootPath = os.path.join(project_root, "datasets")
    # 单个数据集完整路径
    datasetPath = os.path.join(datasetRootPath, target_dataset)

    # 结果文件的创建
    resultRootPath = os.path.join(project_root, "results", "Results(TVDE)")
    if not os.path.isdir(resultRootPath):
        os.makedirs(resultRootPath, exist_ok=True)

    # 构造结果文件路径
    resultFileName = f"{os.path.splitext(target_dataset)[0]}_(TVDE).xls"
    resultPath = os.path.join(resultRootPath, resultFileName)

    # 新建Excel文件（如果不存在）
    if not os.path.exists(resultPath):
        workbook = xlwt.Workbook()
        workbook.add_sheet(target_dataset)
        workbook.save(resultPath)

    print("-----------------------------", "Current data:", target_dataset, "-----------------------------")

    '''
    加载数据
    '''
    rawData = np.loadtxt(datasetPath, delimiter=',', encoding='utf-8-sig')
    feat = rawData[:, :-1]
    label = rawData[:, -1]

    '''
    标准化
    '''
    minmax = preprocessing.MinMaxScaler()
    feat = minmax.fit_transform(feat)

    '''
    使用filter进行初步降维
    '''
    # 先保存原始特征数，打印初始信息
    original_num_features = feat.shape[1]
    print(f"样本数量为： {feat.shape[0]}")
    print(f"样本初始特征数量为： {original_num_features}")

    if (feat.shape[1] >= 7000):
        Score = reliefF_feature_ranking(feat, label)
        top_index = select_top_features_by_percentage(Score, selection_percentage=0.05)
        feat = feat[:, top_index]
        # 打印筛选后的特征数量
        print(f"经过ReliefF算法初步筛选后的特征数量为: {feat.shape[1]}")


    # 初始化参数
    NP = 40  # 种群大小
    size = feat.shape[1]  # 特征数量
    xMin = 0  # 下界
    xMax = 1  # 上界
    F = 0.2  # 缩放因子
    CR = 0.8  # 交叉因子

    failed_elite_ratio = 0.1  #失败精英池规模
    elite_ratio = 0.2  # 精英池规模

    gen = 0  # 代数
    maxGen = 100  # 最大迭代次数

    for times in range(1):
        print("第", times + 1, "次实验\n")

        fitnessVal = np.ones(NP)  # 初始化适应度值
        crossoverFitnessVal = np.ones(NP)  # 初始化适应度值

        xPopulation = popInitialization(NP, size)
        for i in range(NP):
            fitnessVal[i] = callFitness(xMatrix=xPopulation, X=xPopulation[i])  # 计算初始适应度值

        flag = 0
        SC = 0

        A = []
        best = np.ones((1, size))

        #轻度停滞阈值T1与重度停滞阈值T2
        T1 = 2
        T2 = 4

        bestVal = fitnessVal[0]
        best = xPopulation[0].reshape(1, -1)

        elite_pool = []  # 精英池存储进化成功的优秀个体
        elite_size = round(NP * elite_ratio)  # 精英池最大容量
        failed_elite_pool = []  # 进化失败精英池，存储最优的不如父向量的试验向量
        # 进化失败精英池参数
        failed_elite_size = round(NP * failed_elite_ratio)  # 失败精英池最大容量

        # 写入excel的内容
        sheetLabel = times
        current_acc = np.zeros((maxGen, 1))

        # 开始计时
        start = time.perf_counter()

        while gen < maxGen:
            # features=0
            #xMutationPop = mutation_rr1(xPopulation, F, NP, size)
            #xMutationPop = mutation_rr2(xPopulation, F, NP, size)
            #xMutationPop = mutation_rr3(xPopulation, F, NP, size)
            #xMutationPop = mutation_ctb1(xPopulation, F, NP, size, best)
            #xMutationPop = mutation_ctr1(xPopulation, F, NP, size)
            #xMutationPop = mutation_NSDE(xPopulation, F, NP, size)
            xMutationPop = mutation_TVDE(xPopulation, F, NP, size, gen, maxGen, best)

            xCorssoverPop = crossover(xPopulation, xMutationPop, CR)

            xPopulation, fitnessVal = survivorSelection(xPopulation, xCorssoverPop, fitnessVal)

            current_acc[gen] = -bestVal
            print('第', gen + 1, '代的准确率为：', current_acc[gen] * 100, '%')
            gen += 1
        end = time.perf_counter()

        # 1. 计算最终选择的特征数量
        if len(best.shape) == 1:
            final_best_individual = best
        else:
            final_best_individual = best[0]
        # 统一用>=0.6统计（和callFitness一致）
        feature_count = np.sum(final_best_individual >= 0.6)

        # 计算最佳适应度
        alpha = 0.8  # 分类错误率权重
        beta = 0.2  # 特征选择占比权重
        O = original_num_features  # 原始总特征数量

        best_accuracy = -bestVal  # 最佳准确率
        err = 1 - best_accuracy  # 分类错误率
        best_fitness = alpha * err + beta * (feature_count / O)  # 计算适应度

        # 构建结果数组
        perResult = np.vstack([
            current_acc,  # 每代准确率
            [end - start],  # 运行时间
            [feature_count],  # 最终特征数量
            [best_fitness]  # 最佳适应度（第103行）
        ])
        write_excel_xls(resultPath, perResult)
        print(target_dataset, "第", times + 1, "次实验结束")
        print(f"选中特征数：{feature_count}")
        print(f"最佳准确率：{best_accuracy * 100}%")
        print(f"最佳适应度：{best_fitness}")
        gen = 0  # 重置代数
    print("Done.")