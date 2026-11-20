# -*- coding: utf-8 -*-
"""任务无关的持续学习统计基础设施。

- ``zhixun_engine.learning.reference``：冻结参照（等频分箱、平滑、空箱零假设阈值校准、
  ref_id / ref_hash / sha256 版本管理与校验）。
- ``zhixun_engine.learning.drift``：输入通道漂移统计（JS 默认、PSI 对照）、聚合判定规则、
  漂移证据（drift_evidence）组装与稳定证据 ID 规则。

气体、轴承、发动机三任务共用；任务专用编排放在 ``tasks/<task>/``。
"""
