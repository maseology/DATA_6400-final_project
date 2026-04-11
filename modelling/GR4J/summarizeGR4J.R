
library(readr)
library(dplyr)
library(ggplot2)

# read data
df <- read_csv("dat/03summarizeGR4J.csv")

# station-maximum KGE
kge_max <- df %>%
  group_by(station) %>%
  summarise(
    KGE_max = max(DIAG_KLING_GUPTA, na.rm = TRUE),
    .groups = "drop"
  )

# exclude negative values
excluded <- sum(kge_max$KGE_max < 0, na.rm = TRUE)

kge_pos <- kge_max %>%
  filter(KGE_max >= 0) %>%
  arrange(KGE_max) %>%
  mutate(
    cdf = row_number() / n()
  )

median_kge <- median(kge_pos$KGE_max)

# plot empirical CDF
ggplot(kge_pos, aes(x = KGE_max, y = cdf)) +
  geom_line(linewidth = 1) +
  geom_vline(
    xintercept = median_kge,
    linetype = "dotted",
    linewidth = 1,
    colour = "black"
  ) +
  labs(
    x = "Station-maximum KGE (KGE ≥ 0)",
    y = "Cumulative probability",
    title = "CDF of Station-Maximum Kling-Gupta Efficiency"
  ) +
  xlim(0,.9)+
  annotate(
    "text",
    x = min(kge_pos$KGE_max),
    y = 0.15,
    hjust = 0,
    label = paste0("Excluded stations (KGE < 0): ", excluded)
  ) +
  annotate(
    "text",
    x = median_kge,
    y = 0.5,
    label = sprintf("Median KGE = %.2f", median_kge),
    hjust = -0.1
  ) +
  theme_bw()

