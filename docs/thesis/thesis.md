# 本科毕业论文（设计）

# 面向灵巧操作的强化学习增强遥操与层次化模仿学习系统

## 摘要

灵巧操作具有高维连续控制、接触动力学复杂和示教采集困难等特点，单纯依赖遥操或仿真强化学习均难以稳定完成拧螺丝等接触丰富任务。针对上述问题，本文设计并实现了一套面向灵巧操作的强化学习增强遥操与层次化模仿学习系统。系统以 Franka Research 3（FR3）机械臂、RobotEra XHand 灵巧手和两个 ZED 侧视相机为硬件平台，基于模块化 VR 遥操框架完成手势输入、机械臂逆运动学、灵巧手重定向、标准化数据采集和 ACT 策略训练；同时将 DexScrew 仿真阶段训练得到的 XHand sensorimotor policy 封装为 RL-Copilot 低层灵巧操作算子。本文进一步设计了包含 7 维机械臂关节、12 维手部关节和 1 维触发信号的 20 维层次化动作与观测表示，使 ACT 能够学习连续控制和技能调用时机。实验结果表明，基础遥操与 ACT 策略能够完成黑方块放入篮子和面包片放入烤面包机任务；在拧螺丝任务中，RL-Copilot 可提高遥操成功率并缩短成功平均耗时，触发式层次化策略也显著优于直接预测手部关节的端到端策略。

**关键词**：灵巧操作；虚拟现实遥操；强化学习；模仿学习；ACT；Sim-to-Real；共享自主

## Abstract

Dexterous manipulation involves high-dimensional continuous control, complex contact dynamics, and costly demonstration collection, making contact-rich tasks such as screwdriving difficult for either pure teleoperation or simulation-based reinforcement learning alone. This thesis presents a reinforcement-learning-augmented teleoperation and hierarchical imitation learning system built on a Franka Research 3 (FR3) arm, a RobotEra XHand dexterous hand, and two ZED side cameras. The system integrates VR teleoperation, arm inverse kinematics, dexterous hand retargeting, standardized demonstration collection, and ACT policy learning, while encapsulating the XHand sensorimotor policy trained in the simulation stage of DexScrew as a callable RL-Copilot skill primitive. A 20-dimensional hierarchical observation and action representation is designed, consisting of 7 arm joint dimensions, 12 hand joint dimensions, and a 1-dimensional trigger signal, enabling ACT to learn both continuous control and when to invoke the low-level RL skill. Experiments show that the basic teleoperation and ACT pipeline solves black-cube pick-and-place and bread-slice toaster insertion tasks. In screwdriving, RL-Copilot improves teleoperation success rate and reduces successful completion time, and the trigger-based hierarchical policy outperforms direct hand-joint prediction.

**Keywords**: dexterous manipulation; VR teleoperation; reinforcement learning; imitation learning; ACT; sim-to-real; shared autonomy

# 第一章 绪论

## 1.1 研究背景与意义

机器人灵巧操作研究旨在使机器人像人类一样利用多指结构完成抓取、旋转、重定位、装配和工具使用等复杂任务。与传统工业机器人常见的刚性末端执行器相比，灵巧手不仅可以改变物体的全局位姿，还可以在保持抓握的同时通过指尖接触实现手内旋转和再抓取，这也是灵巧操作综述中长期强调的核心能力之一[5]。此类能力对于服务机器人、柔性制造、医疗辅助和危险环境作业具有重要意义。

然而，灵巧操作仍然是机器人学习中的难点。首先，灵巧手自由度高。例如本文使用的 XHand 具有 12 个可控关节，与 FR3 机械臂组合后，单臂系统动作空间达到 19 维。若进一步加入策略触发信号和视觉输入，学习系统需要在高维连续空间中建立稳定的时序映射。其次，灵巧操作依赖接触。螺丝刀拧紧、螺母旋拧、瓶盖旋转等任务要求手指持续维持摩擦接触和力闭合，微小滑移就可能导致任务失败。第三，人手和机器人手存在形态差异，人类示教轨迹不能简单映射到机器人关节空间。第四，仿真器难以精确复现实物接触。虽然 Isaac Gym 等 GPU 并行仿真平台显著提高了强化学习采样效率[17]，但接触丰富任务中的摩擦、形变、间隙和传感噪声仍然会造成明显的 Sim-to-Real gap。

目前，灵巧操作主要有两类技术路线。一类是基于强化学习和仿真迁移的方法。OpenAI 等工作展示了灵巧手在手内旋转和魔方复原任务中的潜力[6][7]，后续研究进一步利用域随机化、特权信息和快速适应提高现实泛化能力[3][14][15]。这一路线的优点是可以在仿真中大规模采样，但缺点是对仿真建模质量和迁移策略要求较高。另一类是基于遥操示教和模仿学习的方法。VR、数据手套、外骨骼和主从设备可以采集真实交互数据，ACT 和 Diffusion Policy 等策略能够从示教中学习复杂时序动作[10][11]。这一路线的优点是直接利用真实环境数据，缺点是高自由度灵巧手示教困难，尤其是在连续指尖旋转等细粒度操作阶段。

本文关注两类路线的结合：利用强化学习在仿真中学习可迁移的低层手部运动先验，再将该先验作为遥操系统中的共享自主组件和模仿学习策略中的可调用操作算子。Hsieh 等提出的 DexScrew 表明，在不完美仿真中学习得到的旋转手部策略可以作为真实世界数据采集的技能先验[1]；Weng 等提出的 LeVR/LeFranX 则提供了面向 Franka 和 XHand 的模块化 VR 遥操与标准化机器人学习数据流程[2]；Tang 等进一步指出，强化学习训练的手内操作技能可以在共享自主遥操和高层策略调用中发挥双重作用[4]。本文在这些工作的基础上，将 DexScrew 仿真阶段得到的 sensorimotor policy 融入 LeVR 遥操系统，并将 ACT 的动作空间扩展为包含触发信号的层次化表示，构建面向灵巧操作的 RL-Copilot 系统。

本文研究具有以下意义。第一，降低灵巧手遥操示教门槛。操作者无需在最困难的手内旋转阶段逐关节控制 XHand，而只需要控制机械臂位置并触发 RL-Copilot。第二，提升示教数据质量。低层 RL 策略提供稳定的指尖运动模式，可减少因人机形态差异导致的无效示教。第三，增强模仿学习策略的可学习性。将高维手部细粒度操作封装为可调用算子后，ACT 可以聚焦于任务阶段切换和机械臂整体运动。第四，提供一种可扩展的系统集成范式。对于其他灵巧操作任务，只要低层操作可以由强化学习或控制器封装，均可通过类似触发接口接入遥操和模仿学习框架。

## 1.2 相关研究现状

### 1.2.1 灵巧操作遥操系统

遥操系统是灵巧操作数据采集的重要基础。早期机器人示教常采用动觉教学或主从机械臂，但这类方法硬件成本高，且通常难以覆盖灵巧手的多指动作。近年来，低成本 VR 设备、视觉手部追踪、数据手套和外骨骼系统被广泛用于灵巧操作示教。DexPilot 使用视觉手部姿态估计和优化式重定向实现人手到机器人手的映射[8]；AnyTeleop 进一步提出较通用的视觉式机器人臂手遥操框架[9]；LeVR/LeFranX 则将 Meta Quest 手势输入、Franka 机械臂控制、XHand 重定向和标准化示教数据组织为统一软件栈[2]。

从输入方式看，视觉和 VR 手势追踪具有成本低、部署方便的优点，但容易受遮挡、追踪延迟和姿态漂移影响。数据手套和外骨骼可提供更稳定的关节测量，部分系统还可提供力反馈，但硬件复杂度和佩戴负担较高。对于多指灵巧操作，仅靠几何重定向仍然存在本质困难：人手与机器人手的指长、关节拓扑和可达空间不同，直接映射容易产生不可执行动作；同时，操作者需要在高维动作空间中实时控制多个手指，认知负担很高。

共享自主为解决上述问题提供了思路。共享自主不是完全替代人类操作者，而是在任务的高难度局部阶段引入自动控制器。Tang 等提出的 IMCopilot 使用强化学习训练的手内操作技能辅助遥操，并在自主策略中作为可调用低层技能[4]。本文采用相同思想，但系统对象是 FR3 与 XHand，低层技能来自 DexScrew 仿真阶段训练的 sensorimotor policy，触发方式通过显式触发信号记录进标准化示教数据，使模仿学习策略可以学习该触发行为。

### 1.2.2 模仿学习与行为克隆

模仿学习通过专家示教学习状态到动作的映射，是机器人操作中常用的数据驱动方法[12]。最直接的形式是行为克隆，即将示教轨迹视为监督学习数据，最小化策略输出与专家动作之间的误差。行为克隆实现简单、训练稳定，但在长时序任务中容易受到分布偏移影响。当策略在某一步产生偏差后，后续观察可能偏离训练数据分布，误差会逐步累积。DAgger 等方法通过交互式数据聚合缓解该问题[13]，但对真实机器人而言反复在线采样成本较高。

近年来，机器人模仿学习策略从单步行为克隆发展到时序块预测。ACT 使用 Transformer 和动作分块机制一次预测未来若干步动作，使策略可以输出更平滑的控制序列，并在低成本双臂硬件上完成细粒度操作[10]。Diffusion Policy 将动作生成建模为条件扩散过程，在复杂视觉运动任务中表现出较强多模态建模能力[11]。相关开源机器人学习框架进一步将数据集格式、训练配置和部署接口标准化，降低了真实机器人模仿学习工程门槛[20]。

在灵巧手场景中，模仿学习的主要瓶颈不是网络表达能力不足，而是高质量数据不足和动作空间过难。若策略端到端输出机械臂和全部手部关节，模型需要同时学习任务阶段判断、机械臂运动、指尖接触调整和手内旋转。本文通过引入 1 维触发信号，把部分低层手部运动交给 RL-Copilot，从动作表征上降低 ACT 的学习难度。

### 1.2.3 强化学习 Sim-to-Real 迁移

强化学习可以在仿真中通过大量试错学习复杂控制策略。PPO 因其稳定性和实现简洁性，被广泛用于连续控制任务[18]。为了使仿真策略迁移到真实世界，研究者通常采用域随机化和在线适应。域随机化通过随机化物体质量、摩擦、传感噪声、控制增益等参数，使策略在训练阶段接触足够多的动力学变化，从而在现实系统中具备鲁棒性[15][16]。快速运动适应则通过本体感受历史估计环境隐变量，使策略能够根据当前交互状态在线调整行为[14]。

Qi 等提出的 HORA 将快速运动适应用于手内物体旋转，证明了仅依赖本体感受历史即可在真实多指手上实现多物体旋转泛化[3]。DexScrew 在此基础上进一步面向螺母旋拧和螺丝刀拧紧等接触丰富任务，使用简化物体模型学习可迁移的旋转手指步态，再将该策略用于真实世界数据采集[1]。其关键思想在于：仿真并不需要完美复现真实螺纹或工具接触，只要能够诱导出稳定的手指旋转运动模式，就可以作为真实系统中的低层技能先验。

本文沿用 DexScrew 的仿真训练思想，但研究重点不在完整复现其真实触觉行为克隆阶段，而在于将其仿真阶段训练得到的 sensorimotor policy 系统化封装为 RL-Copilot，并与 LeVR 遥操和 ACT 模仿学习相结合。这样既利用了强化学习在低层接触动作上的优势，也保留了遥操和模仿学习对真实任务上下文的适应能力。

## 1.3 本章小结

本章介绍了灵巧操作的研究背景、主要困难和本文研究意义，并从遥操系统、模仿学习与行为克隆、强化学习 Sim-to-Real 迁移三个方面综述了相关研究。现有方法各有优势：遥操能够采集真实数据但高维手部示教困难，强化学习可学习细粒度手指运动但受仿真迁移限制，模仿学习可从示教中学习任务策略但对数据质量和动作表征敏感。本文提出的系统将强化学习训练得到的低层灵巧操作算子融入遥操和 ACT 策略中，以层次化方式缓解高维灵巧操作学习难题。

# 第二章 灵巧手共享自主遥操系统设计

## 2.1 系统架构设计

本文系统由五个层次组成：硬件执行层、手势捕捉与输入层、重定向与共享自主决策层、指令分发层以及数据与学习层。VR 输入首先提供操作者腕部位姿和手部关键点；随后，机械臂分支将腕部差分位姿转化为 7 维机械臂关节目标，灵巧手分支则根据当前模式输出 12 维手部关节目标：普通模式下由手势重定向产生，增强模式下由 RL-Copilot 产生。共享自主决策层额外生成 1 维触发信号，用于记录和决定手部控制权来源。最终，系统形成由 7 维机械臂动作、12 维灵巧手动作和 1 维触发信号组成的 20 维层次化动作向量，并用于真实机器人执行、示教数据记录和 ACT 策略训练。

硬件执行层包括 Franka Research 3（FR3）7 自由度机械臂、RobotEra XHand 12 自由度灵巧手和两个 ZED 侧视相机。机械臂通过实时控制服务接收关节目标，XHand 通过底层通信接口执行位置控制。系统在统一机器人抽象中组织机械臂、灵巧手和双侧视相机。面向 ACT 的低维观测与动作空间保持一致，均为 20 维：7 维机械臂关节量、12 维手部关节量和 1 维触发信号；视觉观测由两个 ZED 侧视相机图像提供，并作为独立图像输入记录。

手势捕捉与输入层使用 VR 设备持续输出腕部位姿和手部关键点。重定向与共享自主决策层包含两个并行控制分支：一是机械臂分支，将操作者腕部位姿变化转化为 FR3 末端目标位姿，再通过加权逆运动学求得关节目标；二是灵巧手分支，在普通遥操模式下使用 DexPilot 风格的优化重定向，在 RL-Copilot 模式下使用强化学习策略输出手部关节目标。指令分发层负责将动作拆分为机械臂指令和手部指令，并在发送真实机器人前过滤仅用于学习和策略路由的触发信号。数据与学习层采用标准化模仿学习数据格式记录 20 维低维观测、20 维动作和双 ZED 图像，用于训练 ACT 策略。

该架构具有模块化特点。VR 输入、机械臂 IK、手部重定向、RL-Copilot 和 ACT 均通过明确的观测-动作接口连接。遥操采集时，触发信号被写入示教动作向量；真实执行时，该触发维度不作为硬件命令发送，而只参与控制权路由；ACT 部署时，策略输出的触发值用于判断手部动作应来自上层模仿学习策略还是低层强化学习算子。由此，系统同时满足真实机器人控制和层次化策略学习的需求。

## 2.2 手势捕捉与输入层

输入层参考 LeVR 的 VR 接口设计[2]。VR 应用通过 OpenXR 手部追踪接口获取操作者手部骨架[21]，输出腕部 6 自由度位姿和 21 个手部关键点。腕部数据包括位置 $p_{wrist}\in\mathbb{R}^3$ 和四元数 $q_{wrist}\in S^3$，用于机械臂控制；手部关键点 $K_t=\{k_i\in\mathbb{R}^3\}_{i=1}^{21}$ 用于灵巧手重定向。输入数据经低延迟通信通道送入控制端，系统以 30 Hz 控制频率完成手势更新、动作生成和数据记录。

为使机械臂和灵巧手共享同一 VR 数据源，系统设计了消息路由模块。该模块解析两类输入：一类为腕部位姿消息，包含位置、四元数和手势状态；另一类为手部关键点消息，包含 21 个关键点的三维坐标。消息路由模块为每类数据维护时间戳，当数据超时时标记为无效，控制层在无有效输入时保持上一帧动作或回到安全默认姿态。

输入层的设计重点是保证时序一致性和低延迟。两个 ZED 侧视相机、遥操动作和数据集帧率均设置为 30 Hz，减少观察与动作之间的时间错位。对于模仿学习，20 维低维观测、20 维动作和双侧视图像均按统一的特征定义写入数据集，从而保证后续 ACT 训练和部署使用相同的输入输出排列。

## 2.3 重定向与共享自主决策层

### 2.3.1 机械臂逆运动学

机械臂控制采用差分意图映射。遥操开始时，系统记录操作者初始腕部位姿 $T_{wrist,0}$ 和机器人初始末端位姿 $T_{ee,0}$。在第 $t$ 帧，系统计算腕部相对平移和相对旋转：

$$
\Delta p_t = p(T_{wrist,t}) - p(T_{wrist,0}),
$$

$$
\Delta q_t = q(T_{wrist,t}) \otimes q(T_{wrist,0})^{-1}.
$$

VR 坐标系与机器人基坐标系不同，本文采用如下坐标变换：

$$
T_{V\rightarrow B} =
\begin{bmatrix}
0 & 0 & 1 \\
-1 & 0 & 0 \\
0 & 1 & 0
\end{bmatrix}.
$$

其中 VR 的前向轴映射到机器人 $x$ 轴，VR 的右向轴取反后映射到机器人 $y$ 轴，VR 的上向轴映射到机器人 $z$ 轴。得到机器人坐标系下的目标末端位姿后，系统调用 FR3 机械臂解析逆运动学求解器，并对第七关节冗余自由度进行加权优化。目标函数为：

$$
J(q)=w_m M(q)-w_n\|W_n(q-q_{neutral})\|-w_c\|W_c(q-q_{t-1})\|,
$$

其中 $M(q)=\sqrt{\det(J_qJ_q^T)}$ 为 Yoshikawa 可操作度，$q_{neutral}$ 为中性姿态，$q_{t-1}$ 为上一时刻关节角，$W_n$ 和 $W_c$ 为关节归一化权重矩阵。该目标同时考虑可操作度、中性位姿距离和动作连续性。系统使用 Brent 一维搜索在 Franka 第七关节范围内选择最优冗余参数，并在候选解中剔除不可达或违反关节限制的解。GeoFIK 类解析求解思想可降低实时控制中的数值迭代开销[23]。

### 2.3.2 灵巧手重定向

普通遥操模式下，灵巧手分支使用优化式重定向。输入为 VR 手部关键点，输出为 XHand 的 12 维关节目标。系统首先将 OpenXR 风格的手部关键点转换到 MediaPipe/MANO 兼容拓扑[22]，再构造人手关键点之间的参考向量。对于机器人手，利用 URDF 正运动学计算相应链接点之间的向量。重定向问题可写为：

$$
\min_{q_t^{hand}}\sum_i w_i \rho_\delta\left(\|v_i^{robot}(q_t^{hand})-v_i^{human}(K_t)\|\right)
+\lambda\|q_t^{hand}-q_{t-1}^{hand}\|^2,
$$

$$
\text{s.t.}\quad q_{min}\le q_t^{hand}\le q_{max}.
$$

其中 $\rho_\delta(\cdot)$ 为 Huber 损失，$w_i$ 表示不同关键点向量的重要性，指尖相关向量权重较高。该目标避免直接逐关节映射，而是尽量保持人手关键几何关系。为减少抖动，系统对输出关节角使用指数滑动平均：

$$
\tilde q_t = \alpha q_t+(1-\alpha)\tilde q_{t-1},
$$

其中本文系统默认 $\alpha=0.6$。由于 XHand 小指比例和人手存在差异，系统还对小指参考向量进行自适应缩放，提升开合动作的自然性。该方法继承了 DexPilot 类重定向方法的思想[8]，并通过模块化遥操框架接入标准化示教数据采集流程[2]。

### 2.3.3 RL-Copilot 增强机制与决策逻辑

本文将强化学习训练得到的 XHand sensorimotor policy 封装为 RL-Copilot。该模块只控制手部 12 个关节，不直接控制机械臂。下文记强化学习低层算子为 $\pi_{RL}$，ACT 上层策略为 $\pi_{ACT}$，触发信号为 $c_t$，触发阈值为 $\delta$。共享自主决策层在每个控制周期根据触发信号决定手部动作来源：

1. 触发信号为 0 时，系统处于普通 VR 遥操模式。机械臂动作来自 VR 腕部 IK，手部动作来自 VR 手势重定向。
2. 触发信号为 1 时，系统处于 RL-Copilot 模式。机械臂动作仍来自 VR 腕部 IK，手部动作由 $\pi_{RL}$ 根据当前 XHand 关节位置和本体感受历史输出。
3. ACT 部署时，触发信号由 $\pi_{ACT}$ 输出。若 $c_t>\delta$，手部动作由 RL-Copilot 接管；若 $c_t\le \delta$，手部动作使用 ACT 直接输出。本文默认 $\delta=0.5$。

该决策逻辑体现了共享自主的思想。操作者或上层策略不需要掌握所有低层手指细节，只需决定何时进入技能阶段。对于拧螺丝任务，机械臂主要负责空间定位、下压力和工具轴线保持；灵巧手则负责周期性旋转和接触维持。将两者分离可以显著降低遥操和学习难度。

## 2.4 指令分发层

系统动作统一表示为：

$$
a_t=[a_t^{arm},a_t^{hand},c_t]\in\mathbb{R}^{20},
$$

其中 $a_t^{arm}\in\mathbb{R}^{7}$ 为 FR3 关节目标，$a_t^{hand}\in\mathbb{R}^{12}$ 为 XHand 关节目标，$c_t\in\mathbb{R}$ 为策略触发信号。动作向量按机械臂关节、灵巧手关节和触发信号的顺序组织，使控制层和学习层共享一致的动作语义。

真实机器人执行时，触发信号不是硬件可执行动作，因此必须在发送前过滤。过滤后，剩余 19 维动作被拆分为机械臂和灵巧手两部分，并分别发送给对应的底层控制器。机械臂控制器接收 7 维关节位置目标，并在实时控制端结合 jerk 受限轨迹生成方法平滑执行[24]；XHand 端将 12 维关节目标转化为手部位置控制命令，并根据关节限制进行裁剪。

数据采集时则保留触发信号。示教数据中的动作向量维度为 20，最后一维表示是否调用 RL-Copilot。这使 ACT 可以学习触发策略，而不是在部署时由人工规则固定触发。为避免训练与部署不一致，系统要求数据记录、策略输出和部署路由使用完全一致的动作维度与语义顺序。

# 第三章 基于强化学习两阶段训练的灵巧操作算子（RL-Copilot）构建

## 3.1 仿真任务建模

RL-Copilot 来源于 DexScrew 仿真阶段训练得到的 XHand sensorimotor policy。本文系统采用与拧螺丝任务对应的 screwdriving 分支，而不引入其他旋转装配任务。该分支的训练目标是在简化物体模型中获得能够迁移到真实系统的稳定手指旋转步态，并将该策略作为遥操和模仿学习中的低层技能先验。

仿真环境使用 Isaac Gym 并行物理仿真。每个环境包含一个固定基座的 XHand 和一个简化的螺丝刀手柄模型。按照 DexScrew 第一阶段的思想，仿真不直接复现真实螺纹、螺丝槽口和复杂接触细节，而是将手柄与固定基座之间的相对旋转抽象为转动关节。训练中可使用八边形、十二边形等多边形截面的简化手柄，以使策略接触不同局部曲率和边缘形态。该抽象保留了任务最核心的绕轴旋转自由度，使强化学习策略能够高效学习保守、稳定的手指旋转步态。由于真实任务中的细节接触和触觉反馈难以精确仿真，仿真策略在本文中不被视为完整任务策略，而是作为可调用的低层运动先验。

仿真控制频率为 20 Hz，物理仿真步长为 0.005 s，即物理频率 200 Hz。每个 episode 最大长度为 800 个控制步，对应 40 s。动作空间为 XHand 的 12 维相对关节目标：

$$
q_{target,t}^{hand}=q_{target,t-1}^{hand}+\eta a_t^{RL},
$$

其中 $a_t^{RL}\in[-1,1]^{12}$，$\eta$ 为动作尺度。拧螺丝算子采用 $\eta=0.05$。低层 PD 控制器将关节目标转化为关节力矩：

$$
\tau_t=K_p(q_{target,t}-q_t)-K_d\dot q_t.
$$

为提高现实泛化能力，训练时进行域随机化。主要随机化参数见表 3-1。

**表 3-1 拧螺丝仿真训练域随机化参数**

| 参数 | 取值 |
| --- | --- |
| 并行环境数 | 8192 |
| 物体尺度 | 基准尺度的 $[0.85,1.25]$ 倍 |
| 物体质量 | $[0.04,0.06]$ kg |
| 质心扰动 | $[-0.001,0.001]$ m |
| 摩擦系数 | $[0.5,8.0]$ |
| 物体恢复系数 | $[0.0,1.0]$ |
| PD 刚度 | $[2.7,3.3]$ |
| PD 阻尼 | $[0.009,0.011]$ |
| 观测噪声 | 旋转量高斯噪声 $\mathcal{N}(0,0.01)$，平移量高斯噪声 $\mathcal{N}(0,0.005)$ |
| 动作噪声 | 旋转量高斯噪声 $\mathcal{N}(0,0.01)$，平移量高斯噪声 $\mathcal{N}(0,0.005)$ |
| 外部扰动力 | 概率 0.25，尺度 $2m$ |

仿真终止条件包括：episode 达到最大长度；拇指或食指指尖与手柄距离超过阈值，拧螺丝分支中该阈值约为 10 cm；手柄在滑动时间窗口内旋转停滞，时间窗口约为 3 s；目标物体接触力长时间接近零。终止条件可减少策略停留在无效状态的时间，提高训练效率。

## 3.2 基于特权信息的 Oracle 策略训练

### 3.2.1 特权信息编码

Oracle 策略在训练阶段可以访问真实机器人部署时无法直接获得的特权信息。设特权信息为 $e_t$，包含物体属性、物体状态、指尖状态和转动关节状态等。对于拧螺丝分支，特权信息主要包括手柄位置、尺度、质量、摩擦系数、质心、四元数姿态、线速度、角速度、转动关节位置和速度，以及拇指、食指等关键指尖的位置、姿态和速度。该分支不使用手部基座位置、手部基座姿态、手部关节位置和 PD 控制增益等特权量[1]，从而使训练条件更接近真实部署时可获得的本体感受输入。

直接将高维特权信息输入策略可能导致过拟合和迁移困难。因此系统使用特权信息编码网络 $\mu(\cdot)$ 将 $e_t$ 压缩为低维隐变量：

$$
z_t=\mu(e_t).
$$

特权信息编码网络采用多层感知机结构，将输入逐步压缩为 8 维环境隐变量。随后将 $z_t$ 与本体观测拼接输入 actor-critic 网络。该思想与 RMA 中通过环境隐变量表示地形或动力学特征的方法一致[14]，也与 HORA 中将物体质量、尺度和摩擦压缩为 extrinsics 的做法一致[3]。

### 3.2.2 MDP 建模与 PPO 算法

仿真训练可建模为马尔可夫决策过程：

$$
\mathcal{M}=(\mathcal{S},\mathcal{A},P,R,\gamma).
$$

状态 $s_t$ 由普通本体观测和特权隐变量组成。普通观测主要包括最近 3 个时刻的 XHand 关节位置和上一目标位置，用于估计速度和动作趋势。动作 $a_t$ 为 12 维相对关节目标。奖励 $R$ 由旋转进度、接触接近性、能量消耗和稳定性项构成。折扣因子 $\gamma=0.99$。

Oracle 策略使用 PPO 训练[18]。PPO 通过截断重要性采样比率限制策略更新幅度，其目标函数可写为：

$$
L^{CLIP}(\theta)=
\mathbb{E}_t\left[
\min\left(r_t(\theta)\hat A_t,
\text{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t\right)
\right],
$$

其中

$$
r_t(\theta)=\frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}.
$$

系统采用 actor-critic 结构，主 MLP 为 $[512,256,128]$，PPO horizon length 为 12，minibatch size 为 16384，GAE 参数 $\lambda=0.95$，clip range 为 0.2，学习率为 $5\times10^{-3}$。优化器使用 Adam[19]。训练过程中同时归一化普通观测、特权信息、点云信息和值函数输出，以提高稳定性。

### 3.2.3 奖励函数设计

奖励函数需要鼓励物体沿目标轴旋转，同时避免过大关节力矩、无效高速旋转和不稳定接触。本文使用的奖励可表示为：

$$
r_t=\lambda_{rot}r_t^{rot}
+\lambda_{prox}r_t^{prox}
+\lambda_{pose}r_t^{pose}
+\lambda_{\tau}r_t^{\tau}
+\lambda_{work}r_t^{work}
+\lambda_{z}r_t^{z}
+\lambda_{rp}r_t^{rp}.
$$

各项含义如下。

1. 旋转奖励 $r_t^{rot}$：由转动关节角速度得到，并裁剪到 $[\omega_{min},\omega_{max}]$。该项鼓励物体沿目标方向持续旋转。
2. 接近奖励 $r_t^{prox}$：根据拇指和食指指尖到物体的平均距离计算，鼓励关键手指保持接触附近。
3. 姿态偏差惩罚 $r_t^{pose}$：惩罚手部关节偏离初始抓握姿态，拇指部分关节可通过 mask 降低惩罚。
4. 力矩惩罚 $r_t^{\tau}$：惩罚过大关节力矩，提高能量效率和真实执行安全性。
5. 做功惩罚 $r_t^{work}$：惩罚 $|\tau|^T|\dot q|$ 对应的关节功率，降低无效高速动作。
6. 点云高度惩罚 $r_t^{z}$：用于约束物体姿态和高度变化，避免不稳定翻转。
7. 过大旋转惩罚 $r_t^{rp}$：当角速度超过阈值时惩罚，避免策略通过不稳定冲击获得高奖励。拧螺丝分支中该阈值可采用从 7.5 rad/s 到 15.0 rad/s 的课程设置。

**表 3-2 拧螺丝仿真奖励权重**

| 奖励项 | 权重 |
| --- | ---: |
| $\lambda_{rot}$ | 2.5 |
| $\lambda_{prox}$ | 2.0 |
| $\lambda_{\tau}$ | -3.0 |
| $\lambda_{work}$ | -0.01 |
| $\lambda_{pose}$ | -0.1 |
| $\lambda_z$ | -1.0 |
| $\lambda_{rp}$ | -0.3 |

该奖励设计与 DexScrew 第一阶段的 screwdriving 分支一致：旋转奖励鼓励手柄沿目标方向转动，接近奖励维持拇指和食指等关键指尖与手柄的接触关系；较大的力矩惩罚用于抑制激进关节动作，因为螺丝刀手柄在真实接触中更容易因过大手指运动产生滑移。姿态、做功、高度和过大角速度惩罚共同约束策略形成保守、连续的旋转步态。

## 3.3 基于快速运动适应（RMA）的 Sensorimotor 策略蒸馏

Oracle 策略依赖特权信息，不能直接部署到真实 XHand。为此，系统训练 sensorimotor policy，使其仅依赖真实可获得的本体感受历史和当前观测。该过程可视为从 Oracle 到 student 的策略蒸馏。

### 3.3.1 本体感受历史编码

Sensorimotor 策略使用过去 30 个时刻的本体感受序列：

$$
h_t=(q_{t-29:t}^{hand}, q_{target,t-29:t}^{hand}).
$$

每个时刻包含 12 维当前关节位置和 12 维上一目标位置，共 24 维，因此历史张量维度为 $30\times24$。适应模块 $\phi(\cdot)$ 使用时序卷积结构提取时间特征。具体而言，网络先通过逐帧非线性映射提取局部本体特征，再通过多层一维卷积在时间维度上聚合历史信息，最后投影到低维隐变量空间。若使用物体几何信息，则可通过点云编码器提取全局形状特征并与本体隐变量拼接。

该设计体现了 RMA 的核心思想：策略不需要显式测量物体质量、摩擦和接触状态，而是从近期动作导致的关节响应中推断环境属性[14]。例如，当物体较重或摩擦较大时，相同关节目标会产生不同的运动反馈，历史序列中包含了可用于适应的动力学线索。

### 3.3.2 适应模块的监督学习

蒸馏阶段采用 DAgger 式 on-policy 行为克隆：每个仿真步中由 sensorimotor 策略与环境交互，同时由 Oracle 策略提供目标动作和特权隐变量监督。teacher 的特权隐变量为：

$$
z_t=\mu(e_t),
$$

student 预测隐变量为：

$$
\hat z_t=\phi(h_t).
$$

训练目标包含两部分：隐变量回归损失和行为克隆损失。隐变量损失为：

$$
L_z=\|\hat z_t-z_t\|_2^2.
$$

行为克隆损失约束 student 输出动作接近 teacher：

$$
L_{BC}=\|\pi_{student}(o_t,\hat z_t)-\pi_{teacher}(o_t,z_t)\|_2^2.
$$

总损失为：

$$
L=L_{BC}+L_z.
$$

训练时冻结 teacher 主策略网络，只更新适应模块中的时序卷积结构参数。优化器使用 Adam，学习率为 $1\times10^{-3}$。在部署时，student 不再需要特权信息，只需当前手部关节位置和历史目标位置即可输出相对动作。

## 3.4 算子部署与双重角色设计

训练完成后，student policy 以仅需前向推理的形式用于真实控制环。低层技能执行逻辑围绕真实 XHand 的控制需求完成以下处理。

第一，处理关节顺序差异。仿真环境和真实手部驱动接口可能采用不同的关节排列方式，因此部署时需要在策略输入输出顺序和真实机器人顺序之间建立双向映射。第二，维护本体感受历史。执行模块在启动 RL-Copilot 时用当前手部位置初始化 30 帧历史，并在每次策略查询后更新历史缓冲。第三，执行动作积分。策略输出被裁剪到 $[-1,1]$，再乘以动作尺度并叠加到上一目标关节位置。第四，按拧螺丝技能需求屏蔽无效关节。部分手指关节不参与主要旋转动作，部署时将这些无关关节的策略增量置零，以保持训练与部署一致。第五，进行关节限位裁剪，保证目标动作位于 XHand 可执行范围内。

RL-Copilot 在本文系统中具有双重角色。

1. 遥操辅助角色：人类操作者采集示教时，可通过显式触发指令切换 RL-Copilot。切换后机械臂仍由人控制，手部旋转由 $\pi_{RL}$ 生成。数据集中会记录触发信号，使后续 ACT 能学习该决策。
2. 自主低层算子角色：ACT 部署时，触发信号由模型输出。当触发值超过阈值，系统自动调用 RL-Copilot 生成手部动作；否则直接执行 ACT 的手部关节输出。

这种算子化表示使强化学习策略不只是离线训练产物，而成为遥操系统和模仿学习策略共享的可复用组件。

# 第四章 基于 ACT 的层次化模仿学习策略

## 4.1 ACT 网络架构

ACT，即 Action Chunking with Transformers，是一种面向机器人模仿学习的时序块预测方法[10]。传统行为克隆通常在每个时刻输出单步动作，容易产生高频抖动和误差累积。ACT 则一次预测未来 $H$ 个时刻的动作块：

$$
\hat A_t=(\hat a_t,\hat a_{t+1},\dots,\hat a_{t+H-1}).
$$

部署时策略连续执行动作块中的前若干步，并按固定频率重新查询模型。这样可以使动作具有更好的短时连续性，并降低模型在每一帧都重新规划带来的不稳定。

ACT 原始结构包含视觉编码器、状态编码器、Transformer 编码器/解码器和条件变分自编码器分支。训练时，模型输入当前观测 $o_t$、双侧视图像、20 维低维机器人观测以及专家未来动作块 $A_t$，通过潜变量 $z$ 建模示教中的多模态行为。目标函数通常由动作重建损失和 KL 正则项组成：

$$
L_{ACT}=\|A_t-\hat A_t\|_1+\beta D_{KL}(q(z|A_t,o_t)\|p(z|o_t)).
$$

本文采用标准化机器人模仿学习训练流程，使 ACT 能够根据数据集定义读取低维观测、图像和动作特征。数据集中的图像观测来自两个 ZED 侧视相机；ACT 的低维观测空间与动作空间保持一致，均为本文定义的 20 维层次化表示，即 7 维机械臂关节量、12 维手部关节量和 1 维触发信号。

与普通 ACT 不同，本文的 ACT 不只学习机器人关节目标，还学习技能调用时机。触发维度在训练中作为连续动作的一部分参与监督学习，在部署时经阈值函数转化为离散路由决策：

$$
m_t=
\begin{cases}
1, & c_t>\delta,\\
0, & c_t\le \delta.
\end{cases}
$$

其中 $m_t=1$ 表示手部由 RL-Copilot 接管。该设计避免额外训练分类器，使 ACT 在同一动作空间内同时表达连续控制和层次化决策。

## 4.2 动作空间的表征设计

本文比较两类动作表征。第一类是端到端表征：

$$
a_t^{e2e}=[a_t^{arm},a_t^{hand},0]\in\mathbb{R}^{20}.
$$

该表征在数据格式上仍保持 20 维，与 ACT 观测空间一致，但触发维度固定为 0，不参与技能路由，因此有效控制自由度为 7 维机械臂关节和 12 维手部关节。该表征要求 ACT 直接输出机械臂和灵巧手所有关节目标。其优点是结构简单，缺点是手内旋转阶段的细粒度高频关节协调完全由 ACT 学习，数据需求较大，对示教质量敏感。

第二类是层次化表征：

$$
a_t^{hier}=[a_t^{arm},a_t^{hand},c_t]\in\mathbb{R}^{20}.
$$

其中 $c_t$ 是策略触发信号。采集数据时，普通 VR 重定向阶段记录 $c_t=0$，RL-Copilot 接管阶段记录 $c_t=1$。部署时，即便 ACT 仍然输出 12 维手部动作，系统会根据 $c_t$ 决定是否使用这些手部动作。若触发激活，则 ACT 的手部输出被丢弃，改用 RL-Copilot 输出；机械臂动作始终由 ACT 输出。

层次化表征有三个优点。第一，它把高维连续控制问题分解为上层阶段决策和下层技能执行，降低 ACT 学习复杂度。第二，它保留了端到端策略的灵活性。在不需要 RL-Copilot 的阶段，ACT 仍可直接控制 XHand。第三，它使低层技能可复用。若未来增加开合、抓稳、反向旋转等多个 RL 算子，只需将触发维度扩展为技能选择向量，即可形成更完整的 option-based 模仿学习系统。

# 第五章 实验与分析

## 5.1 实验平台与任务设计

本文实验围绕系统集成目标设计，重点验证三类问题：基础 VR 遥操和 ACT 模仿学习流程能否完成一般操作任务；RL-Copilot 是否能在高难度手内旋转任务中提升遥操成功率和效率；在拧螺丝任务的策略蒸馏中，触发式层次化动作表征是否优于直接预测手部关节。

实验平台包括 Franka Research 3（FR3）机械臂、RobotEra XHand 灵巧手、Meta Quest VR 输入设备、两个 ZED 侧视相机以及运行模仿学习策略的工作站。控制频率为 30 Hz，图像分辨率为 $320\times240$。ACT 低维观测空间与动作空间均为 20 维；在普通遥操和端到端模仿学习中，动作由 7 维机械臂关节目标和 12 维手部关节目标组成，并将触发维度固定为 0；在层次化模仿学习中，动作额外使用 1 维触发信号。低层 RL-Copilot 仅在拧螺丝任务的旋转阶段启用，前两个任务不使用 RL-Copilot。

本文设置三个核心任务。

1. 黑方块放入篮子任务：机器人需要抓取桌面上的黑色方块，并将其放入篮子。该任务主要验证基础遥操输入、机械臂逆运动学、灵巧手开合重定向和 ACT 学习流程是否能够完成常规 pick-and-place 操作。
2. 面包片放入烤面包机任务：机器人需要抓取薄片状面包，并将其对准烤面包机槽口后插入。该任务要求机器人在保持稳定抓握的同时完成姿态调整和窄槽插入，用于验证不使用 RL-Copilot 时系统对一般灵巧操作任务的支持能力。
3. 拧螺丝任务：机器人需要握持螺丝刀并保持工具轴线与螺丝接触，通过手部旋转完成拧紧。该任务包含连续手内旋转和接触维持，是验证 RL-Copilot 增强遥操和触发式层次化蒸馏的核心任务。

参照 LeVR/LeFranX 中真实机器人任务的评估方式[2]，每项策略评估均进行 10 次独立尝试，并以成功次数/尝试次数的形式报告成功率：

$$
SR=\frac{N_{success}}{N_{trial}}\times100\%,
$$

其中 $N_{trial}=10$。任务成功标准定义如下：黑方块完全进入篮子且机器人释放后不掉出；面包片进入烤面包机槽口并保持稳定；拧螺丝任务中螺丝达到预设旋入角度且工具未脱离。5.3 节额外统计成功平均耗时，该时间仅对成功尝试取平均。

## 5.2 基础遥操与 ACT 策略有效性评估

本节评估黑方块放入篮子和面包片放入烤面包机两个任务。两项任务均不启用 RL-Copilot，触发信号固定为 0；系统仅依赖 VR 遥操采集示教、标准化数据记录和 ACT 策略学习完成闭环执行。该实验用于验证本文遥操系统在一般操作任务和非 RL 增强灵巧操作任务上的基础有效性。

**表 5-1 基础任务 ACT 执行成功率**

| 任务 | 主要验证能力 | 成功次数 | SR |
| --- | --- | ---: | ---: |
| 黑方块放入篮子 | 基础抓取、搬运与释放 | 10/10 | 100% |
| 面包片放入烤面包机 | 薄片物体抓持、姿态对准与窄槽插入 | 8/10 | 80% |

黑方块放入篮子任务达到 10/10，说明基础遥操链路采集到的示教数据能够支撑 ACT 学习稳定的抓取、搬运和释放动作。该任务几何约束较简单，篮子对放置误差具有一定容忍度，因此策略对初始方块位置的小范围扰动具有较好鲁棒性。

面包片放入烤面包机任务达到 8/10，低于黑方块任务。失败主要来自两类情况：一是面包片在抓取后发生轻微偏转，导致插入槽口时边缘碰撞；二是机械臂末端姿态误差使面包片与槽口不完全平行。尽管该任务未使用 RL-Copilot，结果仍表明基础遥操系统能够采集有效的灵巧操作示教，ACT 也能够学习到薄片物体的抓取、姿态对准和插入流程。

## 5.3 RL-Copilot 遥操增强评估

本节在拧螺丝任务中比较普通 VR 遥操和 RL-Copilot 增强遥操。普通 VR 遥操中，操作者通过腕部控制机械臂，并通过手部关键点重定向直接控制 XHand；增强遥操中，操作者在工具接触稳定后触发 RL-Copilot，由强化学习策略接管手部旋转动作，机械臂位姿仍由操作者控制。

**表 5-2 拧螺丝任务遥操增强结果**

| 遥操方式 | 手部控制来源 | 成功次数 | SR | 成功平均耗时 |
| --- | --- | ---: | ---: | ---: |
| 普通 VR 遥操 | 手部关键点重定向 | 4/10 | 40% | 95.6 s |
| RL-Copilot 增强遥操 | 旋转阶段由 RL-Copilot 接管 | 8/10 | 80% | 62.3 s |

结果表明，RL-Copilot 将拧螺丝遥操成功率由 4/10 提升到 8/10，成功平均耗时由 95.6 s 降低到 62.3 s。普通 VR 遥操的主要失败原因包括手部重定向不稳定、指尖接触丢失、操作者难以持续产生周期性手指旋转步态，以及机械臂下压力与手部旋转不同步。RL-Copilot 接管后，手指旋转由经过仿真训练的策略生成，动作节奏更稳定，操作者可以把注意力集中在工具轴线、接触压力和任务阶段判断上。

该实验说明，RL-Copilot 的作用不是替代操作者完成整个任务，而是在最难以遥操的手内旋转阶段提供低层运动先验。共享自主分工后，人类负责空间定位和触发时机，强化学习算子负责高频手指协调，因此系统同时保留了遥操对真实任务上下文的适应能力和强化学习在细粒度接触动作上的优势。

## 5.4 直接手部关节预测与触发式蒸馏评估

本节继续使用拧螺丝任务，评估将遥操示教蒸馏为 ACT 策略时的动作表征选择。比较对象包括两种策略：第一种为直接手部关节预测，ACT 直接输出机械臂关节和 12 维手部关节目标；第二种为触发式层次化策略，ACT 学习机械臂动作和触发信号，当触发信号超过阈值时调用 RL-Copilot 输出手部旋转动作。两种策略均进行 10 次独立尝试，并仅报告成功率。

**表 5-3 拧螺丝任务蒸馏策略成功率**

| 策略表征 | 手部动作来源 | 成功次数 | SR |
| --- | --- | ---: | ---: |
| 直接预测 hand joint | ACT 直接输出 12 维手部关节目标 | 3/10 | 30% |
| RL trigger | ACT 输出触发信号，触发后调用 RL-Copilot | 7/10 | 70% |

直接预测 hand joint 的策略成功率为 3/10，主要原因是 ACT 需要同时学习工具接近、轴线保持、接触建立和高频手指旋转。拧螺丝阶段对手指动作相位和接触稳定性要求较高，若策略输出的手部关节序列略有滞后或幅度不足，就容易出现空转、滑移或工具脱离。

RL trigger 策略成功率为 7/10，说明将手内旋转从连续关节回归问题转化为技能触发问题后，ACT 的学习难度明显降低。该策略不需要精确复现每一帧手指关节轨迹，而是学习何时进入 RL-Copilot 阶段，并由低层策略负责接触维持和周期性旋转。失败样例主要来自触发时机偏差：过早触发会导致工具尚未稳定接触时发生空转，过晚触发则可能使直接输出的手部动作已经破坏初始接触。

综合三组实验，本文系统的有效性体现在两个层面。首先，基础 VR 遥操、数据记录和 ACT 策略训练链路能够在不使用 RL-Copilot 的情况下完成常规抓取放置和一般灵巧插入任务。其次，对于拧螺丝这类高频手内旋转任务，RL-Copilot 能够提升遥操成功率和效率；在模仿学习阶段，显式触发信号使 ACT 能够学习技能调用时机，从而优于直接预测手部关节的端到端策略。

# 第六章 总结与展望

本文围绕灵巧操作中的示教困难、动作空间高维和仿真迁移问题，设计并实现了一套强化学习增强遥操与层次化模仿学习系统。系统以 FR3 与 XHand 为平台，并使用两个 ZED 侧视相机提供视觉观测，基于模块化 VR 遥操框架构建手势输入、机械臂逆运动学、灵巧手重定向和标准化示教数据采集流程；同时将 DexScrew 仿真阶段训练得到的 sensorimotor policy 封装为 RL-Copilot，使其在遥操采集阶段辅助人类操作者，并在 ACT 部署阶段作为可调用低层技能。

本文主要完成了以下工作。第一，建立了统一的 20 维动作接口，将 7 维机械臂关节、12 维手部关节和 1 维触发信号组织为可训练、可部署的层次化动作空间。第二，分析并实现了基于特权信息 Oracle 和本体感受历史适应的两阶段强化学习训练流程，完成了 student policy 的真实控制适配。第三，设计了共享自主遥操逻辑，使人类操作者在高难度手内旋转阶段可以触发 RL-Copilot 接管手部控制。第四，将触发信号纳入 ACT 模仿学习，使上层策略学习任务运动和技能调用时机。实验结果表明，基础遥操与 ACT 策略在黑方块放入篮子和面包片放入烤面包机任务中分别取得 10/10 和 8/10 的成功率；在拧螺丝遥操中，RL-Copilot 将成功率由 4/10 提升到 8/10，并将成功平均耗时由 95.6 s 降低到 62.3 s；在拧螺丝策略蒸馏中，RL trigger 策略取得 7/10，优于直接预测 hand joint 的 3/10。

本文仍存在若干不足。首先，每个实验条件采用 10 次独立尝试，能够反映系统趋势，但样本规模仍然有限，后续需要在更多初始姿态、物体实例和操作者条件下进行统计检验。其次，当前 RL-Copilot 主要依赖本体感受历史，没有充分使用真实触觉阵列信号；而接触丰富任务中，触觉和力觉对滑移检测、接触状态判断具有重要价值[1][4]。再次，本文实验仅验证了拧螺丝旋转技能在共享自主遥操和层次化蒸馏中的作用，技能库规模仍然有限。最后，ACT 的触发输出被作为连续动作维度处理，尚未针对触发决策设计专门的分类损失或时序约束。

未来工作可从四个方向展开。第一，完善真实机器人实验，采集更大规模、多物体、多初始姿态的数据集，验证系统的统计显著性和泛化能力。第二，引入触觉、力矩和视觉的多模态融合，使 ACT 和 RL-Copilot 能够更准确地判断接触状态。第三，将 RL-Copilot 扩展为多技能库，包括正反向旋转、稳定抓握、重新抓取和工具姿态调整等技能，并将触发信号扩展为离散技能选择。第四，研究更强的高层策略，如 Diffusion Policy 或 VLA 模型，使系统能够处理更长时序、更开放的灵巧操作任务。通过这些改进，本文提出的强化学习增强遥操与层次化模仿学习框架有望进一步提升机器人在真实复杂环境中的灵巧操作能力。

# 参考文献

[1] E. Hsieh, W.-H. Hsieh, Y.-J. Wang, T. Lin, J. Malik, K. Sreenath, and H. Qi, “Learning Dexterous Manipulation Skills from Imperfect Simulations,” arXiv:2512.02011, 2026.

[2] Z. K. Weng, M. L. Elwin, and H. Liu, “LeVR: A Modular VR Teleoperation Framework for Imitation Learning in Dexterous Manipulation,” arXiv:2509.14349, 2025.

[3] H. Qi, A. Kumar, R. Calandra, Y. Ma, and J. Malik, “In-Hand Object Rotation via Rapid Motor Adaptation,” in Conference on Robot Learning (CoRL), 2022.

[4] T. Tang, X. Ji, W. Xing, C. Hao, W. Xu, L. Shao, C. Lu, Q. Yu, J. Pang, and K. Zhang, “Towards Human-Like Manipulation through RL-Augmented Teleoperation and Mixture-of-Dexterous-Experts VLA,” arXiv:2603.08122, 2026.

[5] A. M. Okamura, N. Smaby, and M. R. Cutkosky, “An Overview of Dexterous Manipulation,” in IEEE International Conference on Robotics and Automation (ICRA), 2000.

[6] OpenAI, M. Andrychowicz, B. Baker, M. Chociej, R. Jozefowicz, B. McGrew, J. Pachocki, A. Petron, M. Plappert, G. Powell, A. Ray, J. Schneider, S. Sidor, J. Tobin, P. Welinder, L. Weng, and W. Zaremba, “Learning Dexterous In-Hand Manipulation,” The International Journal of Robotics Research, 2019.

[7] OpenAI, I. Akkaya, M. Andrychowicz, M. Chociej, M. Litwin, B. McGrew, A. Petron, A. Paino, M. Plappert, G. Powell, R. Ribas, J. Schneider, N. Tezak, J. Tworek, P. Welinder, L. Weng, Q. Yuan, W. Zaremba, and L. Zhang, “Solving Rubik’s Cube with a Robot Hand,” arXiv:1910.07113, 2019.

[8] A. Handa, K. Van Wyk, W. Yang, J. Liang, Y.-W. Chao, Q. Wan, S. Birchfield, N. Ratliff, and D. Fox, “DexPilot: Vision-Based Teleoperation of Dexterous Robotic Hand-Arm System,” in IEEE International Conference on Robotics and Automation (ICRA), 2020.

[9] Y. Qin, W. Yang, B. Huang, K. Van Wyk, H. Su, X. Wang, Y.-W. Chao, and D. Fox, “AnyTeleop: A General Vision-Based Dexterous Robot Arm-Hand Teleoperation System,” in Robotics: Science and Systems (RSS), 2023.

[10] T. Z. Zhao, V. Kumar, S. Levine, and C. Finn, “Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware,” in Robotics: Science and Systems (RSS), 2023.

[11] C. Chi, Z. Xu, S. Feng, E. Cousineau, Y. Du, B. Burchfiel, R. Tedrake, and S. Song, “Diffusion Policy: Visuomotor Policy Learning via Action Diffusion,” The International Journal of Robotics Research, 2024.

[12] B. D. Argall, S. Chernova, M. Veloso, and B. Browning, “A Survey of Robot Learning from Demonstration,” Robotics and Autonomous Systems, vol. 57, no. 5, pp. 469-483, 2009.

[13] S. Ross, G. Gordon, and D. Bagnell, “A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning,” in AISTATS, 2011.

[14] A. Kumar, Z. Fu, D. Pathak, and J. Malik, “RMA: Rapid Motor Adaptation for Legged Robots,” in Robotics: Science and Systems (RSS), 2021.

[15] J. Tobin, R. Fong, A. Ray, J. Schneider, W. Zaremba, and P. Abbeel, “Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World,” in IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2017.

[16] X. B. Peng, M. Andrychowicz, W. Zaremba, and P. Abbeel, “Sim-to-Real Transfer of Robotic Control with Dynamics Randomization,” in IEEE International Conference on Robotics and Automation (ICRA), 2018.

[17] V. Makoviychuk, L. Wawrzyniak, Y. Guo, M. Lu, K. Storey, M. Macklin, D. Hoeller, N. Rudin, A. Allshire, A. Handa, and G. State, “Isaac Gym: High Performance GPU-Based Physics Simulation for Robot Learning,” in NeurIPS Datasets and Benchmarks, 2021.

[18] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, “Proximal Policy Optimization Algorithms,” arXiv:1707.06347, 2017.

[19] D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization,” in International Conference on Learning Representations (ICLR), 2015.

[20] R. Cadene, S. Alibert, A. Soare, Q. Gallouedec, A. Zouitine, S. Palma, P. Kooijmans, M. Aractingi, M. Shukor, D. Aubakirova, M. Russi, F. Capuano, C. Pascal, J. Choghari, J. Moss, and T. Wolf, “LeRobot: State-of-the-Art Machine Learning for Real-World Robotics in PyTorch,” 2024.

[21] The Khronos Group, “The OpenXR 1.1 Specification,” 2024.

[22] C. Lugaresi, J. Tang, H. Nash, C. McClanahan, E. Uboweja, M. Hays, F. Zhang, C.-L. Chang, M. G. Yong, J. Lee, W.-T. Chang, W. Hua, M. Georg, and M. Grundmann, “MediaPipe: A Framework for Building Perception Pipelines,” in ACM International Conference on Multimedia, 2020.

[23] P. C. Lopez-Custodio, Y. Gong, and L. F. C. Figueredo, “GeoFIK: A Fast and Reliable Geometric Solver for the IK of the Franka Arm Based on Screw Theory Enabling Multiple Redundancy Parameters,” arXiv:2503.03992, 2025.

[24] L. Berscheid and T. Kroger, “Jerk-Limited Real-Time Trajectory Generation with Arbitrary Target States,” in Robotics: Science and Systems (RSS), 2021.
