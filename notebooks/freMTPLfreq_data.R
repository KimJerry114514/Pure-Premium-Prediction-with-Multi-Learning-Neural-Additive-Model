library(zoo)
library(xts)
options(timeout = 600)
install.packages("CASdatasets",repos = "https://dutangc.perso.math.cnrs.fr/RRepository/pub/",type = "source")
library(CASdatasets)
data(freMTPLfreq)
data(freMTPLsev)

head(freMTPLfreq)
head(freMTPLsev)

library(dplyr)
nrow(freMTPLfreq)
length(unique(freMTPLfreq$PolicyID))# 说明freMTPLfreq的PolicyID列没有重复值
nrow(freMTPLsev)
length(unique(freMTPLsev$PolicyID))# 一份保单可能对应多个理赔事件

# 先对 freMTPLsev 进行聚合，使其与 freMTPLfreq 对应的保单层级一致,再进行合并
# 按 PolicyID 汇总理赔信息
sev_summary <- freMTPLsev %>%
  group_by(PolicyID) %>%
  summarise(TotalClaimAmount = sum(ClaimAmount, na.rm = TRUE),
            ClaimCount = n()) %>%
  mutate(PolicyID = as.character(PolicyID)) 
# 格式统一为字符串
freMTPLfreq <- freMTPLfreq %>%
  mutate(PolicyID = as.character(PolicyID))

freMTPLsev <- freMTPLsev %>%
  mutate(PolicyID = as.character(PolicyID))

# 与频率表合并
merged_data <- freMTPLfreq %>%
  left_join(sev_summary, by = "PolicyID") %>%
  mutate(
    TotalClaimAmount = ifelse(is.na(TotalClaimAmount), 0, TotalClaimAmount),
    ClaimCount = ifelse(is.na(ClaimCount), 0, ClaimCount)
  )

head(merged_data)

# 导出文件
write.csv(merged_data, "C:\\Users\\bndsb\\Desktop\\毕业论文\\ANAM\\freMTPL.csv", row.names = FALSE)


# 另一份数据源
data(freMTPL2freq)
data(freMTPL2sev)

head(freMTPL2freq)
head(freMTPL2sev)

library(dplyr)
nrow(freMTPL2freq)
length(unique(freMTPL2freq$IDpol))# 说明freMTPL2freq的IDpol列没有重复值
nrow(freMTPL2sev)
length(unique(freMTPL2sev$IDpol))# 一份保单可能对应多个理赔事件

# 先对 freMTPL2sev 进行聚合，使其与 freMTPL2freq 对应的保单层级一致,再进行合并
# 按 IDpol 汇总理赔信息
sev_summary <- freMTPL2sev %>%
  group_by(IDpol) %>%
  summarise(TotalClaimAmount = sum(ClaimAmount, na.rm = TRUE),
            ClaimCount = n())
# 格式统一为字符串
freMTPL2freq <- freMTPL2freq %>%
  mutate(IDpol = as.character(IDpol))

freMTPL2sev <- freMTPL2sev %>%
  mutate(IDpol = as.character(IDpol))

# 与频率表合并
merged_data <- freMTPL2freq %>%
  left_join(sev_summary, by = "IDpol") %>%
  mutate(
    TotalClaimAmount = ifelse(is.na(TotalClaimAmount), 0, TotalClaimAmount),
    ClaimCount = ifelse(is.na(ClaimCount), 0, ClaimCount)
  )

head(merged_data)

# 导出文件
write.csv(merged_data, "C:\\Users\\bndsb\\Desktop\\毕业论文\\ANAM\\freMTPL2.csv", row.names = FALSE)


# 分别导出
# 安装并加载所需的包
library(CASdatasets)
library(dplyr)
library(arrow)  # 用于 Parquet 格式导出

# 加载数据
data(freMTPL2freq)
data(freMTPL2sev)
head(freMTPL2freq)
head(freMTPL2sev)
# 确保保单ID列为字符型
freMTPL2freq <- freMTPL2freq %>%
  mutate(IDpol = as.character(IDpol))

freMTPL2sev <- freMTPL2sev %>%
  mutate(IDpol = as.character(IDpol))

write.csv(freMTPL2freq, "C:\\Users\\bndsb\\Desktop\\freMTPL2freq.csv", row.names = FALSE)
write.csv(freMTPL2sev, "C:\\Users\\bndsb\\Desktop\\freMTPL2sev.csv", row.names = FALSE)


