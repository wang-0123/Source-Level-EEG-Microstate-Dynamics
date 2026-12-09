library(readxl)   
library(dplyr)    
library(lme4)     
library(lmerTest)
library(emmeans)  

dat <- read_excel("D:\\LME_协变量\\LME_duration.xlsx")

dat <- dat %>%
  mutate(
    # 核心变量
    Subject  = factor(Subject),
    Group    = factor(Group, levels = c("Control", "Mild", "Moderate", "Severe")),
    State    = factor(State, levels = c("A", "B", "C", "D", "E")),
    duration = as.numeric(duration),
    
    # --- 新增协变量处理 ---
    # 分类变量转为 factor
    Sex      = factor(Sex),    # 假设 Excel 中是 1/2 或 M/F
    # 连续变量转为 numeric
    Age      = as.numeric(Age),
    BDI      = as.numeric(BDI)  # 抑郁评分
  )

# 3. 建立线性混合效应模型 (LME)
m2 <- lmer(duration ~ Group * State + Age + Sex + BDI + (1 | Subject), 
           data = dat)


# 4. 查看模型统计结果
summary(m2)
anova(m2, type = 3) # III型方差分析，查看主效应和交互效应的显著性

# 5. 事后比较 (Post-hoc Analysis)
posthoc <- emmeans(m2, ~ Group | State)

# 6. 成对比较
pairs_result <- pairs(posthoc, adjust = "holm") 

# 打印结果
print(pairs_result)