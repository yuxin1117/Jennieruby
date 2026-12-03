<!-- Page 1 -->

115 风 景

- 

园 林

摘要：在城市存量更新与儿童友好城市建设的背景下，儿童友好口袋公园已成为补齐城市儿童活动空间短板的核心载体，但其设计面临着土地碎片化且

传统设计效率低下的问题。针对通用扩散模型在景观垂类设计中精细化控制能力弱、专业语义匹配度低的痛点，文章以儿童友好口袋公园平面设计为对象，

提出了语义驱动的设计解构方法，并构建了尺度、布局、色彩、特征要素四维专业语义标签框架。依托 FLUX 模型的 Transformer 自注意力机制，结合

LoRA 微调与 ControlNet 边界约束，实现了生成优化。实验显示，优化后样本的结构相似度（SSIM）提升了 6.04%，感知差异（LPIPS）降低了约 0.78%。

最终，文章提出协同设计工作流，为景观领域智能化设计的落地提供了参考。

Abstract：Against the backdrop of urban stock renewal and the construction of child-friendly cities, child-friendly pocket parks have become key

carriers for addressing the shortage of urban activity spaces for children. However, their design faces challenges such as land fragmentation and inefficiency in traditional design approaches. To tackle the shortcomings of general diffusion models—namely weak fine-grained control and low degree

of alignment with professional semantics—in landscape design, this paper focuses on child-friendly pocket park layout and proposes a semantic driven design deconstruction method. A four-dimensional framework of professional semantic labels covering scale, layout, color, and key features is constructed. Leveraging the Transformer-based self-attention mechanism of the FLUX model, combined with LoRA fine-tuning and ControlNet boundary constraints, generative optimization is achieved. Experimental results show that the structural similarity (SSIM) of the optimized samples increased by 5.9%, while the perceived difference (LPIPS) decreased by approximately 0.78%. Finally, a collaborative design workflow is proposed,

providing a reference for the intelligent implementation of landscape design.

关键词：生成式景观设计；适儿化；口袋公园；FLUX 模型；专业语义映射

Keywords：generative landscape design；child-friendly design；pocket parks；FLUX model；professional semantic mapping 作者：王昕洁　浙江大学平衡建筑研究中心

　　　　　　　浙江大学建筑设计研究院有限公司　高级工程师（通讯作者）

　　　李文清　浙江大学平衡建筑研究中心

　　　　　　　浙江大学农业与生物技术学院　硕士研究生

DOI：10.19875/j.cnki.jzywh.2026.09.034

引言

在存量规划背景下，适儿化口袋公园已成为

弥补城市儿童活动空间缺口的关键载体 \[1,2\]。此类

公园多依托于城市街角、老旧社区内部或商业区

周边的消极剩余空间，其设计面临着城市土地资

源碎片化，传统设计工具效率不高的问题。近年来，

生成式人工智能（GenAI）凭借无须复杂渲染、快

速创作的特性，为启发设计思路提供了新路径 \[3\]。

景观领域的人工智能应用从早期的生成对抗

网络（GAN）演进为扩散模型（Diffusion Models）

的方案生成 \[4\]。与受限于 U-Net 架构的早期模型

相比，2024 年发布的 FLUX 模型引入 Transformer

自注意力机制，再结合低秩微调（LoRA）技术与

控制网络（ControlNet），设计师可实现从草图到

视觉效果良好的方案生成，有效补齐了早期模型在

实景渲染上的短板。然而，针对适儿化景观这一高

度强调专业与细节约束的垂类场景，现有模型存在

明显的“语义鸿沟”\[5\]。现有开源数据集的视觉标

签颗粒度较粗，且缺失针对景观专业维度的系统拆

解，导致通用扩散模型在处理此类细分场景时，难

以实现精细化控制 \[6\]。本文调查了主流景观 LoRA

模型，发现其多沿用粗放的视觉元素标注模式，无

法捕捉设计核心特征，导致设计师精细化控制调试

效率低下 \[7,8\]。

科学的标注是实现人工智能学习景观垂类

样本从视觉表象转向专业逻辑特点的关键，标

签深度决定了模型对图面学习的意图把握 \[7,9\]。

# 语义驱动的景观生成式设计优化研究——以 FLUX 模型下儿童友

# 好口袋公园平面设计为例

## Research on Semantic-Driven Optimization of Generative Landscape Design: A Case Study

## of Child-Friendly Pocket Park Plan Design Based on the FLUX Model

鉴于此，本研究提出一种知识驱动的景观语义

特征解构方法，构建尺度、布局、色彩、特征

要素四维专业语义标签框架。结合 FLUX.1-dev

模型、LoRA 优化与 ControlNet 约束，建立景

观要素与人工智能生成间的“文本—图像”映射，

为“设计师主导—人工智能专业辅助”的协同

设计工作流提供实证参考 \[10,11\]。

1 研究现状与标签体系构建

1.1 景观生成的技术演进 在人工智能驱动风景园林辅助设计的演进历

程中，生成算法的逻辑更迭深刻影响了平面识别

与方案渲染的精准度\[12\]。早期研究以 GAN 为核心，

通过生成器与判别器的博弈过程，实现从场地信

息到视觉表现的映射 \[4\]。尽管 GAN 已能实现色块

渲染的自动化转化 \[12\]，但存在训练不稳且缺乏多

维控制的局限，难以满足精细化设计需求 \[13,14\]。随

后，扩散模型的出现标志着景观生成由单纯像素

拟合转向“语义—图像”解构。以Stable Diffusion 1.5

（SD 1.5）为代表的模型通过迭代去噪，建立了文

本与图像的深层关联，初步实现了中小尺度布局

构思与概念设计 \[3,4\]。然而，受限于 U-Net 架构在

处理高清像素逻辑上的局限，SD 1.5 难以达到落

地性强的专业平面渲染图生成标准 \[13\]。

2024 年，FLUX.1 的发布提供了全新范式。该 模型采用 Transformer 自注意力机制取代 U-Net，

建立了图像像素与文本编码间的跨模态映射，细 节表现与一致性优于 SDXL 等模型 \[15\]。在适儿

化口袋公园场景中，FLUX.1 结合 LoRA 微调与

ControlNet 约束，为高质量景观平面优化提供了核

心技术支撑 \[16-19\]。

1.2 景观标签标注与提示词工程现状 生成式人工智能在景观设计领域的应用深

度高度依赖于科学的提示词（Prompt）框架，

这是实现设计意图与模型生成结果精准耦合的

底层支撑 \[20\]。在 SD 结合 ControlNet 的主流工

作流中，结构化的指令（涵盖场景、要素、视

角等）是确保方案适配场地的基础。对于 LoRA

垂类微调模型，标签标注的准确度影响了模型

的理解深度与使用时的提示词，触发词（Trigger

Word）则是激活特定语义特征的核心锚点 \[9\]。

大型文生图预训练模型通常经过 10 亿组以

上的“文本—图像”数据对进行训练，通常以文

本控制生成图像。然而，现有对通用大模型进行

微调的景观 LoRA 模型提示词范式仍存在局限。

本文针对 2024 年 8 月 LiblibAI 平台景观类 LoRA

模型开展调研，采用 additional networks 功能

统计 LoRA 模型的训练词频 \[ 如“几何口袋空间

lora V1.0\_ 几何空间 lora1.0”“hlam 滑板公园

\_ 细节加强（测试）\_0.5”“如是园 \_ 景观彩平 图 \_ 小清新风格 \_v1.0\_1.0”等 \]。结果显示，高

频词绝大多数集中在浅层视觉和通用描述，如场

景（Outdoors、Scenery）、 基 础 要 素（Tree、


<!-- Page 2 -->

116 Building、Road、Blue Sky、No Humans） 及 构

图视角（From Above）等。这种浅层描述缺乏景

观专业维度的系统化解构，导致模型难以捕捉更

细致的专业核心逻辑。由于专业规范的缺失，设

计师在实际应用中往往陷入低效的提示词调试，

难以生成符合意图的人工智能方案。因此，构建

一套能将景观专业逻辑映射为机器视觉语义的精 细化标注框架，已成为生成式人工智能在景观垂

类领域扩大应用的关键。

1.3 适儿化口袋公园设计原则及其特征语义 映射

适儿化口袋公园设计需兼顾专业规范与儿童

行为心理。场地受城市肌理制约，分为街角型与

跨街型。为引导人工智能从视觉模拟转向逻辑生

成，本研究将设计原则拆解为四类核心视觉标签。

空间尺度依活动需求划分为：400 ～ 2000 m2 、 2000 ～ 5000 m2 及 5000 ～ 10000 m2\[21\]，作为规 模标签的物理基准，直接影响功能容量与安全感

知。布局强调低认知负荷与强流动性，常利用几

何形态增强空间识别性 \[22,23\]。本研究将布局细化

为侧重自然探索的“曲线型”与强化功能分区的“折

线型”。色彩标签基于年龄偏好分为“饱和明快型”

（针对幼儿）与“自然原生型”（针对学龄儿童）\[24\]。

特征要素则归纳为游乐设施与艺术装置，以构建

具备高识别性的适儿化视觉语境。

2 研究方法与实验基础

2.1 核心技术原理 本研究构建了基于 FLUX 模型、LoRA 技术与

ControlNet 的生成路径（图 1），以缓解通用模型

在景观设计中的落地可用性差的问题。景观平面图

涉及复杂的空间拓扑与材质信息，早期 SD 系列模

型受 U-Net 架构局限，常导致方案质量不佳 \[4\]。 本研究利用 LoRA 微调策略，在不改变主干网络的

前提下，通过训练低秩矩阵加权重，强化补充模型

对特定设施与色彩策略的绘制能力，定向微调有效

降低了算力需求，并使生成结果与常规公园设计形

成专业区分。应用中，通过触发词，更精准地引导

LoRA 生成设计 \[9\]。为严格适配场地红线，本研究

引入 ControlNet 模块，将边界线稿作为约束条件，

形成“语义＋几何”的双重控制模式。ControlNet

通过解析 Canny 线稿，干预扩散过程，确保图像

在呈现丰富材质细节的同时，几何骨架符合场地限

制。该路径实现了设计规范与生成效能的协同。

2.2 研究路线与数据预处理 本研究以适儿化口袋公园平面设计为核心

场景，旨在探讨视觉标签优化对生成式人工智

能模型效果的驱动机制，建立了一套涵盖数据

准备、核心链路与标注、效果验证的研究路径（图

1）。具体研究步骤分为三个阶段。 （1）数据准备：筛选高质量适儿化口袋公

园平面样本，并执行标准化格式预处理，确保

样本的专业性与统一性。数据源自 gooood、

Pinterest 等专业平台，经人工筛选获得 120 张

真实建成适儿化口袋公园平面图。选择建成案

例的标准在于其细节丰富且落地性强，且严格

采用固定视角平面图，涵盖街角、老旧社区、

商业区等多类场地 \[25\]。本研究摒弃了传统的固

定像素（如 1024×1024）裁剪方式，避免场

地边缘设计信息的缺失。基于 ResAdapter 域

一致性分辨率适配理论，研究将图片统一分割 为以 1536×1024 为主导、长宽单边像素介于

512 ～ 2048 且为 32 倍的画幅比例 \[26\]。

（2）核心链路与标注：分别构建“常规机

器反推标签”与“精细化人工层级标签”两组

训练集，通过控制变量法进行标注优化。标注 完成后，基于 FLUX.1 架构，利用低秩自适应

（LoRA）策略完成适儿化场景的专项训练。

（3）效果验证：开展还原度对比实验，定

量分析两类标签对原始设计特征的捕捉能力。验

证模型对尺度、布局、色彩、特征要素等标签的

响应准确率，同时分析多标签组合下的协同响应

效果，明晰模型在复杂设计需求下的应用边界。

2.3 适儿化口袋公园视觉标签构建优化 科学且符合景观设计习惯的精细化标注，是

实现生成式人工智能从通用视觉生成向垂类专业

设计落地的重要基础。为提升模型对适儿化设计

逻辑的理解精度，本研究在借鉴行业主流结构的

基础上，搭建了“场景＋视角＋垂类细分特征标签”

的层级框架 \[27\]。该框架将适儿化口袋公园的设计

特征转化为尺度、布局、色彩、特征要素，旨在

实现从感性设计到理性标签的精准转译（表 1）。

以“Child-friendly Pocket Park”为核心触

发词，并固定平面视角。标注过程建立了图文

映射关系，将设计规范量化为视觉语义。为验

证优化效果，本研究设立对比实验：对照组（模

型 I）采用主流工具自动生成的通用标签（涵盖

场景、元素、光影等），缺乏专业维度拆解；

实验组（模型Ⅱ）则采用本研究构建的精细化

人工标签。两组在样本与参数上保持完全一致，

仅通过标注模式的差异化控制，为对照实验提

供可控的数据基础（图 2）。

2.4 LoRA 训练与测试集样本生成统一参数

采用 FLUX.1-dev fp8 作为基础模型，基

于 NVIDIA RTX 4090 平 台， 通 过 低 秩 自 适 应

（LoRA）方法微调训练样本共 120 张，设置

迭代周期 16 轮（总计 19200 步）。参数配置

上，固定随机种子 1337，批次大小与梯度累积 图 1　基于 FLUX 的适儿化口袋公园平面生成研究路径（图片来源：作者自绘）

<!-- Image omitted -->


<!-- Page 3 -->

117 风 景

- 

园 林

步数均为 1。学习率设定为 0.0001，其中文本

编码器与 Transformer 学习率分别为 2e-05 和

0.0002，并配合余弦退火调度器及 1000 步预热。

针对平面图高密度信息，将 LoRA 网络维度定

为 16，采用 8 位 AdamW 优化器及 bf16 混合

精度训练。在生成阶段，引入 ControlNet 工作

### 流以实现场地几何约束：设置LoRA权重为1.00，

### Canny控制强度为0.70（介入区间0.00～0.35），

### 兼顾生成画面质量与场地红线的刚性要求。

3 实验结果分析与讨论

3.1 评价指标与实验流程

### 生成实验旨在探讨模型对标签的学习规律

### 及适用性，并结合定量指标与目视分析构建评价

体系。还原度评价采用 SSIM 与 LPIPS 进行量化。

SSIM 衡量图像结构一致性，数值趋于 1 表示还

原度越高 \[28\]；LPIPS 则通过深度特征评估感知

相似度，数值越低代表视觉一致性越高 \[29\]。在

### 专业维度准确性方面，研究针对尺度、布局、色

### 彩与特征要素四大维度设定了细化标准。

（1）尺度维度：基于《公园设计规范》\[30\]

### 等标准，从道路、设施、植物尺度的合理性进

### 行判定。例如，要求主步道宽度≥ 1.20 m，且

### 设施尺度（如座椅、树池）需与空间面积保持

### 正确的比例关系。

### （2）布局维度：从形状、流线、分区及边

### 界的合理性进行分析。要求路径与功能区以适

### 儿化的曲线或特定折角直线为主，流线需清晰

### 且无断头路，分区应符合动静结合逻辑。

（3） 色 彩 维 度： 结 合 K-means 聚 类 与

### HSV 色彩模型进行量化分析。提取每张图片占

比最高的 10 个主题色簇进行属性拆解，以存在

饱和度 S ＞ 0.75 且明度 V ＞ 0.40 的主题色簇

### 作为饱和明快型的判定标准，若不存在则为自

### 然原生型。

### （4）特征要素：重点考量模型对适儿化专

### 属符号的捕捉能力及其与活动区的衔接合理性，

### 强调需具备明显特征的适儿化设施。

### 为全面评估优化后标签体系的有效性，设

### 计验证实验。

### 实验一：样本还原对照实验。在控制训练

### 样本与参数一致的前提下，对比模型 I（常规优

### 化前标签）与模型Ⅱ（优化后标签）的还原能力。

通过计算 1200 张测试图的 SSIM 与 LPIPS 指标，

并利用独立样本 t 检验验证组间差异，量化标签

### 优化的提升效果。

### 实验二：维度准确性测试。基于优化模型，

### 将固定场地形态（街角型、跨街型）加载为

ControlNet 底图，构建多标签叠加 Prompt，验

### 证单因素和复合因素，在不同场地生成样本，

### 分析标签间的协同响应，探讨短板叠加效应及

### 场地形态对准确性的影响，界定复杂设计需求

### 下的应用边界。

3.2 优化前后标签样本还原对照分析

### 样本还原实验从宏观层面验证了精细化人

工标注对模型学习能力的提升效果。以 6 个典

### 型被训练样本为对照，分别使用Ⅰ组、Ⅱ组训

### 练时，对应样本标注的标签作为输入 Prompt

### 进行测试复现。总体来看，优化前Ⅰ组（n ＝

600）与优化后Ⅱ组（n ＝ 600）的 SSIM 差异

显著（t ＝ 3.19，p ＝ 0.0016），均值由 0.0795

（SD ＝ 0.0252）提升至 0.0843（SD ＝ 0.0272），

增幅约 6.04%。同时，LPIPS 由 0.8154 下降至

### 0.8090，表明整体上Ⅱ组训练图像结构相似性、

感知相似度均有显著提升。样本 1 ～ 6 样本（每

组每个样本 n ＝ 100）来看，Ⅱ组在多数样本

中均取得更高 SSIM 值，如样本 3 由 0.0865 提

升至 0.1039、样本 5 由 0.0941 提升至 0.1255、

样 本 6 由 0.0587 提 升 至 0.0813；LPIPS 亦 下

降，如样本 6 由 0.7822 降至 0.7671。尽管个

别样本（如样本 1、2）SSIM 略有下降，但其

LPIPS 仍由 0.8744 降至 0.8543、由 0.8448 降

### 至 0.8092，说明感知相似度优化后Ⅱ组好于优

### 化前Ⅰ组。结合目视方法分析，Ⅱ组普遍较Ⅰ组

维

度 范

围 细分类目 标签（中/英）

场

景 全

局 适儿化口袋公

园 适儿化口袋公园 Child-friendly Pocket Park

视

角 全

局 平面图 平面图 top-down view

尺 度 全

局 小型口袋公园 小型口袋公园（400～2000 ㎡）small-sized pocket park

中型口袋公园 中型口袋公园（2000～5000 ㎡）medium-sized pocket park

大型口袋公园 大型口袋公园（5000～10000 ㎡）large-sized pocket park

局

部 水域 小型水面 small water area

路径 窄路 narrow path、宽路 wide path 等

设施 大型沙坑 large sandpit、大型滑梯 large slide 等

植物 小型乔木 small trees、大型乔木 large tree、大型草坪 large lawn 等

布

局 全

局 曲线型 曲线型 Curvilinear Design

折线型 折线型 Angular Design

局

部 铺装 图案 多边形/六边形 hexagonal/polygonal、方形 square、星形 star-shaped plaza、三角

形 colorful triangular areas、曲线/弧形/弯曲 Curvilinear/curved/winding、条纹/

条状 striped/lined/belt、格子/棋盘格 checkered/grid pavement、斑点 spotted 等

活动区 游戏活动区 playground、沙水体验区 sand zone、自然探索区 vegetation area 等

路径 形状 曲线路径 curved path、线性路径 Linear path

拓扑 环线型 circular path、分支型 Branched path

设施 形状 基础几何：星形 star-shaped plaza、层叠 layered

仿生异形：乐器造型 guitar-shaped/violin-shaped、动物造型 spider-shaped wooden

seats、科幻造型 silver rocket/spaceship-shaped/white ship facility 等 位置 上方 top、下方 bottom、左侧 left side、右侧 right side、中心 center 等

色

彩 全

局 饱和明快型 饱和明快型 Saturated and bright colors style

自然原生型 自然原生型 Natural and original colors style

局

部 铺装 蓝色铺装 blue pavement、灰色铺装 gray pavement、彩色铺装 colorful pavement、

蓝橙铺装 blue-orange pavement 等

植物 秋季树木 autumn trees、绿色植被 green vegetation 等

设施 黄棕场地 yellow-brown playground、彩色圆形设施 colorful circular facilities、蓝

色白色设施 blue-white facility 等

特

征

要

素 局

部 运动设施 运动设施 exercise facilities、运动场地 sports field 、球场 soccer field 等

游戏设施 游戏设施 recreational facilities、游戏标识 game markings、螺旋滑梯 spiral slide、

沙坑 sandpit、滑梯 slide、跷跷板 seesaw、秋千 swings 等

景观小品 艺术装置 art installation、景观灯 landscape lights、霓虹灯 neon lights、装饰圆环

decorative circles、雕塑 sculpture 等 表 1　场景＋视角＋垂类细分特征的标签集（表格来源：作者自绘）

图 2　标签词频统计（图片来源：作者自绘）

<!-- Image omitted -->


<!-- Page 4 -->

118 还原（图 1），Ⅰ组在粗放标签下，常出现视角

混乱、要素缺失及结构松散等问题，而Ⅱ组在儿

童活动设施、路径组织与绿地边界等复杂要素的

表达上更为完整清晰且一致性强。结果表明，通

过对景观专业维度进行层级化与结构化标注，可

有效提升语义精度，缓解通用模型在垂类场景学

习中因标签颗粒度过粗而导致的语义模糊。

3.3 多维标签复合生成 综合两类场地红线轮廓在单个维度的响应准

确率，特征要素（91.04%）＞色彩构成（82.71%）

＞布局形状（81.04%）＞尺度（74.17%）。特征 要素准确率最高，与大量已有的 LoRA 模型分类一

致，色彩维度结合 K-means 聚类与 HSV 色彩模型

量化分析可得，饱和明快型生成图的色相核心高度

集中在 0 ～ 70°的红橙黄系（占比超 60%），且

饱和度（75 ～ 90%）与明度（60% ～ 85%）符

合高饱和、中高明度的指标标准，扩散模型对于高

频视觉信号及全局语义标签具有较强的捕捉能力，

但在处理细粒度空间规则与精准比例约束时，仍存

在明显的感知瓶颈。布局上，曲线型样本占比较多，

但模型对折线逻辑的生成更稳健，曲线方案易出现

形态失真、断头路或过度留白，说明其对复杂流线

的连续性理解不足。此外，模型对小尺度特征捕捉

较好，在大尺度场景下易出现要素比例失衡，如基

础设施尺度大于乔木的情况。

协同准确率上，出现显著的短板叠加效应

（图 3）。两类形状场地复合组合的协同准确率均

值为 48.54%。场地形态对空间维度的短板具有放

大效应，跨街型场地的协同准确率（54.58%）显

著高于街角型场地（42.50%），说明不规则的边

界条件会进一步加剧模型在空间逻辑上的失效。

统计显示，协同失效的主要诱因源于单一维度短

板（62.35%）以及多维度特征之间的语义冲突

（37.65%）。这表明在设计工作流中，单一维度

的逻辑错误会通过级联反应影响整体方案的专业

可用性。

FLUX 扩散模型在适儿化口袋公园场景中的

学习效率呈现出从“视觉表象”向“专业逻辑”

递减的趋势。模型更易掌握粗粒度结构、全局语

义、视觉表现内容（如色彩风格、特征要素标志

物），而对细粒度规则、弱相关特征及精准比例

的学习则受到限制。基于此，本研究提出一种“设 参考文献： \[1\]孙青丽.儿童友好理念助推城市公共空间微更新策略解 析\[J\].广东园林,2023,45(1):55-58. \[2\]国家发展改革委,等.关于推进儿童友好城市建设的指导 意见\[EB/OL\].(2021-09-30)\[2026-04-12\].https://www.gov.

cn/zhengce/zhengceku/2021-10/21/content\_5643976.htm. \[3\]徐蕴博.基于稳定扩散模型的中小尺度风景园林空间布 局方案生成探索\[J\].建筑与文化,2024(9):268-271. \[4\]周怀宇,刘海龙.人工智能辅助设计：基于深度学习的风 景园林平面识别与渲染\[J\].中国园林,2021,37(1):56-61. \[5\]HUANG Y,LI T J.Design Efficacy Evaluation of a Landscape Information Modeling-Stable Diffusion(LIM SD)-based Approach for Ecological Engineered Landscaping Design:A Case Study of an Urban River Wetland\[J\]. Landscape Architecture Frontiers,2024,12(5):68-81. \[6\]Chen Minshuo,Mei Song,Fan Jianqing,et al.An Overview of Diffusion Models: Applications, Guided Generation, Statistical Rates and Optimization\[PP/OL\].(2024-04-11) \[2026-04-12\].https://arxiv.org/abs/2404.07771. \[7\]HUANG R,LIN H,CHEN C,et al.PlantoGraphy:Incorporating Iterative Design Process into Generative Artificial Intelligence for Landscape Rendering\[C\]//Proceedings of the CHI Conference on Human Factors in Computing Systems. Honolulu:ACM,2024. \[8\]ALKHATEEB G,VELDI M,STORIE JT,et al.AI-Assisted Landscape Character Assessment:A Structured Framework for Text Generation,Scenario Building,and Stakeholder Engagement Using ChatGPT\[J\].Land,2025,14(9):1842. \[9\]邹挺揆,麦华,刘月涵,等.基于 Stable Diffusion 的 LoRA 模 型训练标签定义对建筑类模型训练效果的影响\[J\].土木建筑 工程信息技术,2025,17(3):25-31. \[10\]ZHANG L,RAO A,AGRAWALA M.Adding Conditional Control to Text-to-Image Diffusion Models\[C\]//2023 IEEE/CVF International Conference on Computer Vision (ICCV).Paris:Institute of Electrical and Electronics Engineers(IEEE),2023. \[11\]YE X,HUANG T,SONG Y,et al.Generating Conceptual Landscape Design via Text-To-Image Generative Ai Model\[J\].Environment and Planning B: Urban Analytics and City Science,2025,52(8):1903-1919. \[12\]张文竹,廖劢,李鑫,等.基于稳定扩散模型的园林景观方 案平面生成研究\[J\].城市建筑空间,2025,32(4):28-33. \[13\]周孜璇,张炜.人工智能（AI）算法在风景园林规划设计 中的演进与适配\[J\].北京林业大学学报,2025,47(11):17-37. \[14\]CHEN R,LUO X,HE Y,et al.Research on the Adaptability of Generative Algorithm in Generative Landscape Design\[J\]. Landscape Architecture,2024,31(9):12-23. \[15\]Greenberg O.Demystifying Flux Architecture\[PP/ OL\].(2025-07-13)\[2026-04-12\].https://arxiv.org/ abs/2507.09595. \[16\]焦一狄.基于Transformer的图像描述生成研究\[D\].北京: 北京工业大学,2022. \[17\]Hu E J,Shen Yelong,Wallis P,et al.LoRA: Low-Rank Adaptation of Large Language Models\[PP/OL\].(2021-06-17) \[2026-04-12\].https://arxiv.org/abs/2106.09685. \[18\]Zhang Lvmin,Rao Anyi,Agrawala M.Adding Conditional Control to Text-to-Image Diffusion Models\[PP/OL\].(2023- 02-10)\[2026-04-12\].https://arxiv.org/abs/2302.05543. \[19\]Black Forest Labs,Batifol S,Blattmann A,et al.FLUX.1 Kontext: Flow Matching for In-Context Image Generation and Editing in Latent Space\[PP/OL\].(2025-06-17)\[2026- 04-12\].https://arxiv.org/abs/2506.15742. \[20\]CHEN R,YI X,ZHAO J,et al.AI for Landscape Planning:Assessing Surrounding Contextual Impact on GAN Generated Green Land Layouts\[J\].Cities,2025,166:106181. \[21\]住房和城乡建社部办公厅.住房和城乡建社部办公厅 关于印发《口袋公园建设指南（试行）》的通知\[EB/OL\]. (2024-06-17)\[2026-04-12\].https://www.gov.cn/zhengce/ zhengceku/202406/content\_6959879.htm. \[22\]刘倩,刘扬.口袋公园儿童友好度评价与设计策略 综述——基于国内实证研究的系统性梳理\[J\].Urban Architecture and Development,2025,3(1):12-15. \[23\]王娜.基于儿童心理学及其行为特征的体验式儿童公园 设计研究\[D\].哈尔滨:东北农业大学,2018. \[24\]LI L,CAI H.Applying LLM-Powered Virtual Humans to Child Interviews in Child-Centered Design\[M\]//Proceedings of the 24th Interaction Design and Children.New York:Association for Computing Machinery,2025. \[25\]马杰.杭州口袋公园设计研究\[D\].杭州:浙江大学,2012. \[26\]Cheng Jiaxiang,Xie Pan,Xia Xin,et al.ResAdapter: Domain Consistent Resolution Adapter for Diffusion Models\[PP/ OL\].(2024-03-04)\[2026-04-12\].https://arxiv.org/ abs/2403.02084. \[27\]张勖媛,苏剑鸣.儿童友好语境下的城市社区开放空间设 计综述\[J\].城市建筑,2022,19(23):108-111. \[28\]ZHOU W,CONRAD A B,RAHIM H S,et al.Image Quality Assessment: from Error Visibility to Structural Similarity.\[J\]. IEEE Transactions on Image Processing : A Publication of the IEEE Signal Processing Society,2004,13(4):600-12. \[29\]ZHANG R,ISOLA P,EFROS A A,et al.The Unreasonable Effectiveness of Deep Features as A Perceptual Metric\[J\]. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition,2018:586-595. \[30\]GB 51192—2016 公园设计规范\[S\]. 计师主导、人工智能辅助”的人机协同模式。

（1）前期阶段：由设计师完成场地分析与行

为研判，人工智能仅提供基础空间框架与色彩参考。

（2）中期阶段：设计师依托层级化标签体系

构建专业 Prompt，使用人工智能结合 ControlNet

刚性约束完成方案发散生成，做好概念前期工作。

（3）后期优化：由设计师对生成方案进行

全维度校验，重点修正尺度、布局及功能逻辑

等专业性错误，并将修正后的优质样本重新纳

入数据集进行二次微调。这种协同路径旨在发

挥人工智能在视觉表达上的辅助优势，同时由

设计师保障景观方案的专业深度与落地性。

结语

研究以适儿化口袋公园为切入点，将景观专

业设计思维转译为层级化的人工智能视觉语义标

签，发现能够提升扩散模型对设计特征的精细捕

捉力，在提升生成方案专业度方面取得了阶段性

进展。此外，模型的学习呈现出明显的梯度差异，

其擅长处理高频纹理与全局色彩等显性特征，但

在应对复杂空间拓扑与物理比例等隐性逻辑时，

仍面临显著的感知瓶颈。限于平面二维视角与标

签数据标注，难以规避严重的比例错配问题。现

阶段提出“设计师专业校验—人工智能视觉生成—

二次微调学习”的人机协同闭环，成为弥补人工 智能专业深度欠缺、保障方案落地性的务实路径。

后续研究需进一步扩充涵盖多种人群与场地微环

境的高质量数据集，探索更具施工落地性的工作

流程，推动人工智能辅助设计完成从单纯的视觉

模拟向专业景观设计生成的跨越。未来，相信学

科会探索出融合空间物理引擎的架构或流程形成

空间智能，赋予生成式设计真正的空间思维。 图 3　维度分析实验结果（图片来源：作者自绘）

<!-- Image omitted -->

