# Charts of the Phase 1, 2 and 3 results. Run from the code folder:
#   Rscript phase2/charts.R [phase 1 results] [phase 2 results] [output folder] [phase 3 results]
# Writes one PNG per chart and all of them in charts.pdf.
library(ggplot2)

args <- commandArgs(trailingOnly = TRUE)
p1  <- if (length(args) > 0) args[1] else "runs/phase1/report_eval"
p2  <- if (length(args) > 1) args[2] else "runs/phase2/ocr"
out <- if (length(args) > 2) args[3] else "runs/phase2/charts"
p3  <- if (length(args) > 3) args[4] else "runs/phase3"
dir.create(out, recursive = TRUE, showWarnings = FALSE)

ink <- "#191919"; grey <- "#666666"; line <- "#e4e4e4"
engine_names <- c(tesseract = "Tesseract", ppocr = "PP-OCR", paddle_vl = "PaddleOCR-VL")
engine_cols  <- c("Tesseract" = "#257de0", "PP-OCR" = "#f47230", "PaddleOCR-VL" = "#00b894")
noise_cols   <- c("Formatting noise" = "#6a4ce2", "Semantic noise" = "#ee7fac")
model_names  <- c("llama3.1-8b" = "Llama 3.1 8B", "qwen2-7b" = "Qwen2 7B", "qwen3.5-9b" = "Qwen3.5 9B")
source_names <- c(text = "Text", table = "Table", formula = "Formula", chart = "Chart", multi = "Multiple")
domain_names <- c(law = "Law", administration = "Administration", textbook = "Textbook")

theme_set(theme_minimal(base_size = 12) + theme(
  text = element_text(colour = ink), axis.text = element_text(colour = grey), axis.title = element_text(colour = grey),
  plot.title = element_text(face = "bold", size = 15), plot.subtitle = element_text(colour = grey, margin = margin(b = 10)),
  plot.caption = element_text(colour = grey, hjust = 0, margin = margin(t = 10)),
  plot.title.position = "plot", plot.caption.position = "plot", plot.margin = margin(14, 18, 12, 14),
  panel.grid.minor = element_blank(), panel.grid.major = element_line(colour = line, linewidth = 0.3),
  legend.position = "top", legend.justification = "left", legend.title = element_blank(),
  strip.text = element_text(face = "bold", hjust = 0), panel.spacing = unit(18, "pt")))

pct    <- function(x) paste0(round(100 * x), "%")
named  <- function(x, labels) factor(labels[as.character(x)], levels = labels)
wilson <- function(k, n, z = 1.96) {
  p <- k / n; mid <- (p + z^2 / (2 * n)) / (1 + z^2 / n)
  half <- z / (1 + z^2 / n) * sqrt(p * (1 - p) / n + z^2 / (4 * n^2))
  data.frame(value = p, lo = mid - half, hi = mid + half)
}
plots <- list()

# ------------------------------------------------------------------ Phase 2: how good is each OCR engine
pages   <- read.csv(file.path(p2, "pages.csv"))
answers <- read.csv(file.path(p2, "answers.csv"))
answers$survived <- answers$survived == "True"
pages$engine   <- droplevels(named(pages$engine, engine_names))
answers$engine <- droplevels(named(answers$engine, engine_names))
pages$domain   <- named(pages$domain, domain_names)
answers$source <- named(answers$evidence_source, source_names)

survival <- function(by) {
  a <- aggregate(answers["survived"], answers[by], function(x) c(k = sum(x), n = length(x)))
  cbind(a[by], n = a$survived[, "n"], wilson(a$survived[, "k"], a$survived[, "n"]))
}

d <- survival("engine")
plots[["1_answers_kept"]] <- ggplot(d, aes(value, engine, fill = engine)) +
  geom_col(width = 0.45) +
  geom_errorbar(aes(xmin = lo, xmax = hi), width = 0.12, colour = ink, linewidth = 0.4, orientation = "y") +
  geom_text(aes(x = hi, label = pct(value)), hjust = -0.35, colour = ink) +
  scale_fill_manual(values = engine_cols, guide = "none") +
  scale_x_continuous(labels = pct, limits = c(0, 1.06), breaks = seq(0, 1, 0.25), expand = c(0, 0)) +
  scale_y_discrete(limits = rev) + theme(panel.grid.major.y = element_blank()) +
  labs(title = "How often the answer is still in the text after OCR", x = NULL, y = NULL,
       subtitle = "Share of questions whose exact answer can still be found in the OCR text",
       caption = paste0(max(d$n), " questions whose answer appears word for word in the clean text. Lines show 95% intervals."))

d <- survival(c("engine", "source"))
few <- unique(as.character(d$source[d$n < 10]))
d <- droplevels(d[d$n >= 10, ])
sizes <- tapply(d$n, d$source, max)
d$panel <- factor(paste0(d$source, " (", sizes[as.character(d$source)], ")"),
                  levels = paste0(names(sizes), " (", sizes, ")"))
plots[["2_answers_kept_by_evidence"]] <- ggplot(d, aes(value, engine, colour = engine)) +
  geom_linerange(aes(xmin = lo, xmax = hi), linewidth = 0.8, orientation = "y") + geom_point(size = 3.2) +
  geom_text(aes(label = pct(value)), vjust = -1, colour = ink, size = 3.3) +
  facet_wrap(~panel, ncol = 2) + scale_colour_manual(values = engine_cols, guide = "none") +
  scale_x_continuous(labels = pct, limits = c(0, 1.02), breaks = c(0, 0.5, 1)) +
  scale_y_discrete(limits = rev, expand = expansion(add = c(0.5, 0.8))) +
  labs(title = "Which kinds of answers survive OCR", x = NULL, y = NULL,
       subtitle = "Share of answers still in the OCR text, by where the answer sits on the page",
       caption = paste0("Number of questions in brackets. Lines show 95% intervals.",
                        if (length(few)) paste0(" Left out, under 10 questions: ", paste(few, collapse = ", "), ".")))

plots[["3_error_by_domain"]] <- ggplot(pages, aes(pmin(cer, 1), engine, fill = engine)) +
  geom_boxplot(width = 0.5, outlier.shape = NA, colour = ink, linewidth = 0.35, staplewidth = 0) +
  facet_wrap(~domain, ncol = 1) + scale_fill_manual(values = engine_cols, guide = "none") +
  scale_x_continuous(labels = pct, limits = c(0, 1), breaks = seq(0, 1, 0.25)) + scale_y_discrete(limits = rev) +
  labs(title = "Character errors per page, by type of document", x = "Character error rate (lower is better)", y = NULL,
       subtitle = "The line inside each box is the middle page; the box holds the middle half of the pages",
       caption = "Pages with an error rate above 100% are drawn at 100%. Outlying pages are not drawn.")

plots[["4_words_kept"]] <- ggplot(pages, aes(word_recall, colour = engine)) +
  stat_ecdf(linewidth = 0.9, pad = FALSE) + scale_colour_manual(values = engine_cols) +
  scale_x_continuous(labels = pct, limits = c(0, 1)) + scale_y_continuous(labels = pct, limits = c(0, 1)) +
  labs(title = "How many of each page's words the OCR found", x = "Words found on the page", y = "Share of pages at or below",
       subtitle = "A curve that stays low until the far right is better: few pages lost many words",
       caption = paste(format(max(table(pages$engine)), big.mark = ","), "pages per engine."))

# ------------------------------------------------------------------ Phase 1: what noise does to the answers
split_cond <- function(d) {
  d$noise <- ifelse(grepl("^formatting", d$cond), "Formatting noise", ifelse(grepl("^semantic", d$cond), "Semantic noise", NA))
  d$level <- factor(sub(".*_", "", d$cond), levels = c("gt", "mild", "moderate", "severe"),
                    labels = c("Clean", "Mild", "Moderate", "Severe"))
  d$model <- named(d$model, model_names)
  d
}
s <- split_cond(read.csv(file.path(p1, "summary.csv")))
clean <- s[s$cond == "gt", ]; none <- s[s$cond == "none", ]
d <- rbind(s[!is.na(s$noise), ], transform(clean, noise = "Formatting noise"), transform(clean, noise = "Semantic noise"))
plots[["5_score_by_noise"]] <- ggplot(d, aes(level, f1, colour = noise, group = noise)) +
  geom_hline(data = none, aes(yintercept = f1), linetype = "dashed", colour = grey, linewidth = 0.5) +
  geom_text(data = none, aes(x = 0.6, y = f1, label = paste("No document:", sprintf("%.2f", f1))), inherit.aes = FALSE,
            hjust = 0, vjust = -0.6, colour = grey, size = 3.2) +
  geom_linerange(aes(ymin = f1_lo, ymax = f1_hi), linewidth = 0.5, position = position_dodge(0.18)) +
  geom_line(linewidth = 0.9, position = position_dodge(0.18)) + geom_point(size = 2.8, position = position_dodge(0.18)) +
  facet_wrap(~model) + scale_colour_manual(values = noise_cols) + scale_x_discrete() + scale_y_continuous(limits = c(0, 0.7)) +
  labs(title = "Phase 1: answer quality falls as the document text gets noisier", x = NULL, y = "F1 score (higher is better)",
       subtitle = "Average score for each model when it reads clean text or text with simulated OCR noise",
       caption = paste(max(s$n), "questions per point. Lines show 95% intervals."))

e <- read.csv(file.path(p1, "effects.csv"))
e <- split_cond(e[e$kind == "relative_drop_vs_gt", ])
plots[["6_relative_drop"]] <- ggplot(e, aes(estimate, level, colour = noise)) +
  geom_vline(xintercept = 0, colour = grey, linewidth = 0.4) +
  geom_linerange(aes(xmin = lo, xmax = hi), linewidth = 0.8, orientation = "y") + geom_point(size = 3) +
  geom_text(aes(label = pct(estimate)), vjust = -1, colour = ink, size = 3.2) +
  facet_grid(noise ~ model) + scale_colour_manual(values = noise_cols, guide = "none") +
  scale_x_continuous(labels = pct) + scale_y_discrete(limits = rev, expand = expansion(add = c(0.4, 0.7))) +
  labs(title = "Phase 1: how much of its score each model loses", x = "Drop in F1 compared with clean text", y = NULL,
       subtitle = "Semantic noise costs more than formatting noise at every level",
       caption = "Lines show 95% intervals. A line that crosses zero means the drop may be chance.")

b <- read.csv(file.path(p1, "by_evidence.csv"))
b <- do.call(rbind, lapply(names(source_names), function(k)
  data.frame(model = b$model, cond = b$cond, source = source_names[[k]], f1 = b[[k]])))
b$source <- factor(b$source, levels = source_names)
b$model  <- named(b$model, model_names)
b$cond   <- factor(b$cond, levels = rev(c("gt", "formatting_noise_mild", "formatting_noise_moderate", "formatting_noise_severe",
  "semantic_noise_MinerU_mild", "semantic_noise_MinerU_moderate", "semantic_noise_MinerU_severe", "none")),
  labels = rev(c("Clean text", "Formatting, mild", "Formatting, moderate", "Formatting, severe",
                 "Semantic, mild", "Semantic, moderate", "Semantic, severe", "No document")))
plots[["7_score_by_evidence"]] <- ggplot(b, aes(source, cond, fill = f1)) +
  geom_tile(colour = "white", linewidth = 1) +
  geom_text(aes(label = sprintf("%.2f", f1), colour = f1 > 0.42), size = 3) + facet_wrap(~model) +
  scale_colour_manual(values = c("FALSE" = ink, "TRUE" = "white"), guide = "none") +
  scale_fill_gradientn(colours = c("#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"), limits = c(0, max(b$f1))) +
  theme(panel.grid = element_blank(), axis.text.x = element_text(angle = 35, hjust = 1), legend.position = "none") +
  labs(title = "Phase 1: scores by where the answer sits on the page", x = NULL, y = NULL,
       subtitle = "Average F1 score; darker is better",
       caption = "Some evidence types have few questions, so small differences there mean little.")

# ------------------------------------------------------------------ Phase 2: what real OCR does to the answers
f <- file.path(p2, "../report_eval/summary.csv")
if (file.exists(f)) {
  s <- read.csv(f)
  s <- s[s$cond != "none", ]
  s$model <- named(s$model, model_names)
  s$cond  <- factor(s$cond, levels = c("gt", names(engine_names)), labels = c("Clean text", engine_names))
  plots[["8_score_by_engine"]] <- ggplot(s, aes(f1, cond, colour = cond)) +
    geom_linerange(aes(xmin = f1_lo, xmax = f1_hi), linewidth = 0.8, orientation = "y") + geom_point(size = 3.2) +
    geom_text(aes(label = sprintf("%.2f", f1)), vjust = -1, colour = ink, size = 3.3) + facet_wrap(~model) +
    scale_colour_manual(values = c("Clean text" = grey, engine_cols), guide = "none") +
    scale_x_continuous(limits = c(0, 0.8)) + scale_y_discrete(limits = rev, expand = expansion(add = c(0.5, 0.8))) +
    labs(title = "Answer quality with text from each real OCR engine", x = "F1 score (higher is better)", y = NULL,
         subtitle = "Average score for each model when it reads the clean text or real OCR output",
         caption = paste(max(s$n), "questions per point. Lines show 95% intervals."))
}

final <- file.exists(file.path(p2, "../results/attribution.csv"))
f <- file.path(p2, "..", if (final) "results" else "results_provisional", "attribution.csv")
if (file.exists(f)) {
  a <- read.csv(f)
  kinds <- c(supported = "Both texts back it", recovered = "Only the clean text", ocr_propagated = "Only the OCR text (OCR error)",
             model_hallucination = "Neither (made up)", refused = "Declined")
  a <- do.call(rbind, lapply(names(kinds), function(k) data.frame(model = a$model, cond = a$cond, kind = kinds[[k]], share = a[[k]])))
  a <- a[a$cond != "none", ]
  a$kind  <- factor(a$kind, levels = rev(kinds))
  a$model <- named(a$model, model_names)
  a$cond  <- factor(a$cond, levels = c("gt", names(engine_names)), labels = c("Clean text", engine_names))
  plots[["9_where_errors_come_from"]] <- ggplot(a, aes(share, cond, fill = kind)) +
    geom_col(width = 0.9, colour = "white", linewidth = 0.7) +
    geom_text(aes(label = ifelse(share >= 0.09, pct(share), ""), colour = kind), position = position_stack(vjust = 0.5),
              size = 3, show.legend = FALSE) +
    facet_wrap(~model, ncol = 1) + scale_y_discrete(limits = rev) + scale_x_continuous(labels = pct, expand = c(0, 0)) +
    scale_fill_manual(values = setNames(c("#257de0", "#00b894", "#f47230", "#6a4ce2", "#d0d0d0"), kinds), breaks = unname(kinds)) +
    scale_colour_manual(values = setNames(c("white", ink, ink, "white", ink), kinds)) +
    theme(panel.grid.major.y = element_blank()) +
    labs(title = "Where the errors come from: which text backs each answer", x = "Share of all answers", y = NULL,
         subtitle = if (final) "Each answer checked against the text the model saw and against the clean text" else
           "PROVISIONAL: judged by an automatic checker that has not yet been compared with human labels",
         caption = paste0("A text can back an answer that is still wrong for the question. With the clean text, ",
                          pct(min(a$share[a$cond == "Clean text" & a$kind == kinds[["ocr_propagated"]]])), " to ",
                          pct(max(a$share[a$cond == "Clean text" & a$kind == kinds[["ocr_propagated"]]])),
                          " still count as OCR errors,\nwhich shows how often the checker is mistaken."))
}

f <- file.path(p2, "..", if (final) "results" else "results_provisional", "gate_errors.csv")
if (file.exists(f)) {
  g <- read.csv(f)
  g <- rbind(data.frame(g[c("model", "cond")], why = "Wrong because of the OCR", k = g$ocr_caused_blocked * g$ocr_caused, n = g$ocr_caused),
             data.frame(g[c("model", "cond")], why = "Wrong anyway", k = g$wrong_anyway_blocked * g$wrong_anyway, n = g$wrong_anyway))
  g <- cbind(g, wilson(g$k, g$n))
  g$model <- named(g$model, model_names)
  g$cond  <- named(g$cond, engine_names)
  g$why   <- factor(g$why, levels = c("Wrong because of the OCR", "Wrong anyway"))
  side <- position_dodge(width = 0.6)
  plots[["17_does_the_check_catch_ocr_errors"]] <- ggplot(g, aes(value, cond, colour = why, group = why)) +
    geom_linerange(aes(xmin = lo, xmax = hi), linewidth = 0.8, orientation = "y", position = side) + geom_point(size = 3, position = side) +
    facet_wrap(~model) + scale_x_continuous(labels = pct, limits = c(0, 1), breaks = c(0, 0.5, 1)) + scale_y_discrete(limits = rev) +
    scale_colour_manual(values = c("Wrong because of the OCR" = "#f47230", "Wrong anyway" = "#257de0")) +
    labs(title = "Does the support check catch errors that the OCR caused?", x = "Wrong answers the check would block (higher is better)", y = NULL,
         subtitle = "The direction changes with the model, so there is no general blind spot for OCR errors",
         caption = paste("An answer is wrong because of the OCR when the same model gets it right with the clean text.",
                         "\nLines show 95% intervals. The checker has not yet been compared with human labels."))
}

f <- file.path(p2, "../abstain/summary.csv")
if (file.exists(f)) {
  a <- read.csv(f)
  a <- rbind(data.frame(a[c("model", "cond")], what = "Answered although the page was removed", rate = a$false_answer_rate, n = a$n_removed),
             data.frame(a[c("model", "cond")], what = "Declined although the page was there", rate = a$false_refusal_rate, n = a$n_evidence_retrieved))
  a <- cbind(a, wilson(round(a$rate * a$n), a$n))
  a$model  <- named(a$model, model_names)
  a$cond   <- factor(a$cond, levels = c("gt", names(engine_names)), labels = c("Clean text", engine_names))
  plots[["10_admits_not_knowing"]] <- ggplot(a, aes(value, cond, colour = cond)) +
    geom_linerange(aes(xmin = lo, xmax = hi), linewidth = 0.8, orientation = "y") + geom_point(size = 3.2) +
    geom_text(aes(label = pct(value)), vjust = -1, colour = ink, size = 3.2) + facet_grid(what ~ model, labeller = label_wrap_gen(22)) +
    scale_colour_manual(values = c("Clean text" = grey, engine_cols), guide = "none") +
    scale_x_continuous(labels = pct, limits = c(0, 1), breaks = c(0, 0.5, 1)) +
    scale_y_discrete(limits = rev, expand = expansion(add = c(0.5, 0.9))) +
    labs(title = "Does the model admit it cannot answer?", x = "Share of questions (lower is better)", y = NULL,
         subtitle = "Two kinds of mistake when the prompt lets the model decline",
         caption = paste0(min(a$n), " to ", max(a$n), " questions per point. Lines show 95% intervals."))
}
# ------------------------------------------------------------------ Phase 3: the risk-adaptive framework
f <- file.path(p3, "sweep.csv")
if (file.exists(f)) {
  s <- read.csv(f)
  who <- c(best_possible = "Best possible choice", adaptive = "Reliability score", random = "Random pages")
  s <- do.call(rbind, lapply(names(who), function(k) data.frame(budget = s$budget, kept = s[[k]], who = who[[k]])))
  s$who <- factor(s$who, levels = who)
  plots[["11_which_pages_to_reread"]] <- ggplot(s, aes(budget, kept, colour = who)) +
    geom_vline(xintercept = 0.2, linetype = "dashed", colour = grey, linewidth = 0.4) +
    geom_line(linewidth = 0.9) + geom_point(size = 2.4) +
    scale_colour_manual(values = setNames(c("#666666", "#257de0", "#f47230"), who)) +
    scale_x_continuous(labels = pct) + scale_y_continuous(labels = pct) +
    labs(title = "Phase 3: choosing which pages to read again", x = "Pages read again by PaddleOCR-VL", y = "Answers still in the text",
         subtitle = "Tesseract reads everything first; the dashed line is the 20% budget used in the tests",
         caption = "The vertical axis does not start at zero. The best possible choice ranks pages using the correct text, which a real system does not have.")
}

final3 <- file.exists(file.path(p3, "results/systems.csv"))
r3 <- file.path(p3, if (final3) "results" else "results_provisional")
if (file.exists(file.path(r3, "systems.csv"))) {
  systems <- c(tesseract = "Tesseract only", random = "Random pages re-read", adaptive = "Risky pages re-read",
               adaptive_rel = "Risky pages re-read + ranking", paddle_vl = "PaddleOCR-VL for all pages", gt = "Clean text")
  y <- read.csv(file.path(r3, "systems.csv"))
  y$model  <- named(y$model, model_names)
  y$system <- named(y$system, systems)

  s <- y[y$policy == "answer everything", ]
  plots[["12_score_by_system"]] <- ggplot(s, aes(f1, system)) +
    geom_point(size = 3.2, colour = "#257de0") + geom_text(aes(label = sprintf("%.2f", f1)), vjust = -1, colour = ink, size = 3.3) +
    facet_wrap(~model) + scale_x_continuous(limits = c(0, 0.8)) + scale_y_discrete(limits = rev, expand = expansion(add = c(0.5, 0.8))) +
    labs(title = "Phase 3: answer quality for each way of reading the documents", x = "F1 score (higher is better)", y = NULL,
         subtitle = "Re-reading covers about 20% of pages. No answers are held back here.",
         caption = "The next chart shows which of these differences are larger than chance.")

  e <- read.csv(file.path(r3, "effects.csv"))
  what <- c("adaptive minus tesseract" = "Re-reading risky pages\nvs Tesseract only", "adaptive minus random" = "Re-reading risky pages\nvs random pages",
            "adaptive minus paddle_vl" = "Re-reading risky pages\nvs PaddleOCR-VL for all", "adaptive_rel minus adaptive" = "Adding reliability\nto the ranking",
            "paddle_vl minus tesseract" = "PaddleOCR-VL for all\nvs Tesseract only")
  e <- e[e$comparison %in% names(what), ]
  e$comparison <- named(e$comparison, what)
  e$model <- named(e$model, model_names)
  plots[["13_what_each_part_adds"]] <- ggplot(e, aes(f1_difference, comparison)) +
    geom_vline(xintercept = 0, colour = grey, linewidth = 0.4) +
    geom_linerange(aes(xmin = lo, xmax = hi), linewidth = 0.8, orientation = "y", colour = "#257de0") + geom_point(size = 3, colour = "#257de0") +
    geom_text(aes(label = sprintf("%+.3f", f1_difference)), vjust = -1, colour = ink, size = 3.1) +
    facet_wrap(~model) + scale_y_discrete(limits = rev, expand = expansion(add = c(0.5, 0.8))) +
    labs(title = "Phase 3: what each part of the framework adds", x = "Change in F1 (right of zero is better)", y = NULL,
         subtitle = "Difference in average score on the same questions",
         caption = "Lines show 95% intervals. A line that crosses zero means the change may be chance.")

  best <- if ("adaptive_rel" %in% read.csv(file.path(r3, "systems.csv"))$system) "adaptive_rel" else "adaptive"
  steps <- list(c("Tesseract, answers everything", systems[["tesseract"]], "answer everything"),
                c("Tesseract, risk score", systems[["tesseract"]], "risk score"),
                c("Framework, answers everything", systems[[best]], "answer everything"),
                c("Framework, Phase 2 gate", systems[[best]], "Phase 2 gate"),
                c("Framework, risk score", systems[[best]], "risk score"))
  o <- do.call(rbind, lapply(steps, function(k) transform(y[y$system == k[2] & y$policy == k[3], ], step = k[1])))
  outcomes <- c(correct = "Correct", wrong = "Wrong", declined = "Not answered")
  o$declined <- 1 - o$answered
  o <- do.call(rbind, lapply(names(outcomes), function(k) data.frame(model = o$model, step = o$step, kind = outcomes[[k]], share = o[[k]])))
  o$kind <- factor(o$kind, levels = rev(outcomes))
  o$step <- factor(o$step, levels = rev(sapply(steps, `[`, 1)))
  plots[["14_right_wrong_declined"]] <- ggplot(o, aes(share, step, fill = kind)) +
    geom_col(width = 0.85, colour = "white", linewidth = 0.7) +
    geom_text(aes(label = ifelse(share >= 0.06, pct(share), ""), colour = kind), position = position_stack(vjust = 0.5), size = 3, show.legend = FALSE) +
    facet_wrap(~model, ncol = 1) + scale_x_continuous(labels = pct, expand = c(0, 0)) +
    scale_fill_manual(values = setNames(c("#257de0", "#f47230", "#d0d0d0"), outcomes), breaks = unname(outcomes)) +
    scale_colour_manual(values = setNames(c("white", ink, ink), outcomes)) + theme(panel.grid.major.y = element_blank()) +
    labs(title = "Phase 3: holding back risky answers trades wrong ones for silence", x = "Share of all questions", y = NULL,
         subtitle = "The risk score removes wrong answers; reading risky pages again brings back correct ones",
         caption = "An answer counts as wrong when its F1 score is below 0.5.")

  h <- read.csv(file.path(r3, "headline.csv"))
  h$model   <- named(h$model, model_names)
  h$measure <- factor(h$measure, levels = c("wrong", "unsupported"),
                      labels = c("Wrong answers", if (final3) "Unsupported answers" else "Unsupported answers (PROVISIONAL)"))
  plots[["15_fewer_wrong_answers"]] <- ggplot(h, aes(reduction_percent / 100, model)) +
    geom_vline(xintercept = 0, colour = grey, linewidth = 0.4) +
    geom_linerange(aes(xmin = lo / 100, xmax = hi / 100), linewidth = 0.8, orientation = "y", colour = "#257de0") +
    geom_point(aes(colour = "Framework"), size = 3.4) +
    geom_point(aes(x = reduction_if_declining_at_random / 100, colour = "Holding back answers at random"), size = 3.4, shape = 17) +
    geom_point(aes(x = reduction_without_rereading / 100, colour = "Risk score without re-reading"), size = 3.4, shape = 15) +
    geom_text(aes(label = pct(reduction_percent / 100)), vjust = -1.1, colour = ink, size = 3.3) +
    facet_wrap(~measure) + scale_x_continuous(labels = pct) + scale_y_discrete(limits = rev, expand = expansion(add = c(0.5, 0.8))) +
    scale_colour_manual(values = c("Framework" = "#257de0", "Risk score without re-reading" = "#6a4ce2", "Holding back answers at random" = "#f47230"),
                        breaks = c("Framework", "Risk score without re-reading", "Holding back answers at random")) +
    guides(colour = guide_legend(override.aes = list(shape = c(16, 15, 17)))) +
    labs(title = "Phase 3: fewer bad answers come from the risk score, not from re-reading", x = "Reduction compared with Tesseract and no holding back", y = NULL,
         subtitle = "Any system that answers less makes fewer mistakes, so compare the framework with both alternatives",
         caption = paste0("Lines show 95% intervals for the framework. It answers ", pct(min(h$answered_framework)), " to ", pct(max(h$answered_framework)),
                          " of the questions; the risk score without re-reading answers ", pct(min(h$answered_without_rereading)), " to ", pct(max(h$answered_without_rereading)), "."))

  a <- read.csv(file.path(r3, "risk.csv"))
  a$model <- named(a$model, model_names)
  a <- rbind(data.frame(model = a$model, score = "Risk score", auc = a$auroc_risk_score), data.frame(model = a$model, score = "Phase 2 gate", auc = a$auroc_phase2_gate))
  plots[["16_spotting_wrong_answers"]] <- ggplot(a, aes(auc, model, colour = score)) +
    geom_vline(xintercept = 0.5, linetype = "dashed", colour = grey, linewidth = 0.4) +
    geom_line(aes(group = model), colour = line, linewidth = 1.2) + geom_point(size = 3.4) +
    geom_text(aes(label = sprintf("%.2f", auc)), vjust = -1.1, colour = ink, size = 3.3, show.legend = FALSE) +
    scale_colour_manual(values = c("Risk score" = "#257de0", "Phase 2 gate" = "#f47230")) +
    scale_x_continuous(limits = c(0.45, 1)) + scale_y_discrete(limits = rev, expand = expansion(add = c(0.5, 0.8))) +
    labs(title = "Phase 3: how well each score spots wrong answers", x = "AUROC (1 is perfect, 0.5 is guessing)", y = NULL,
         subtitle = "Chance that a wrong answer gets a higher risk than a right one")
}
# ------------------------------------------------------------------ save
for (n in names(plots)) ggsave(file.path(out, paste0(n, ".png")), plots[[n]], width = 9, height = 5.6, dpi = 200, bg = "white")
pdf(file.path(out, "charts.pdf"), width = 9, height = 5.6)
for (p in plots) print(p)
invisible(dev.off())
cat(length(plots), "charts written to", out, "\n")
