# =============================================================================
# Step 1a (restricted) — Consolidation of the ICA source files
# Only runnable by users with access to the original ICA files, which are NOT
# redistributed (they contain producer identification data). Place them in
# data/raw_private/ (git-ignored). Output reproduces the public CSV exactly:
# 1,677 raw -> 61 duplicates removed (6-decimal rounding) -> 4 outside Colombia
# -> 1,612 records.
# =============================================================================
source(here::here("R/00_setup.R"))
library(readxl); library(stringr)
RAW <- here::here("data/raw_private")

clean_num <- function(v) {
  if (is.numeric(v)) return(as.numeric(v))
  s <- str_replace_all(str_trim(as.character(v)), " ", "")
  neg <- str_starts(s, "-"); s <- str_remove(s, "^-"); s <- str_remove(s, "^0+(?=\\d)")
  s <- ifelse(neg, paste0("-", s), s)
  one_comma <- str_count(s, ",") == 1 & str_count(s, "\\.") == 0
  s[one_comma] <- str_replace(s[one_comma], ",", ".")
  both <- str_count(s, ",") >= 1 & str_count(s, "\\.") >= 1
  s[both] <- vapply(s[both], function(z) {
    last <- max(unlist(gregexpr("[,.]", z)))
    paste0(gsub("[,.]", "", substr(z, 1, last - 1)), ".", substr(z, last + 1, nchar(z)))
  }, "")
  suppressWarnings(as.numeric(s))
}
is_positive <- function(x) {
  s   <- tolower(str_trim(as.character(x)))
  num <- suppressWarnings(as.numeric(s))
  !is.na(x) & (str_detect(s, "posit") | s %in% c("1", "si", "sí", "yes", "true") |
                 (!is.na(num) & num > 0))
}

legacy <- read_excel(file.path(RAW, "solo_presencias.xlsx")) |>
  transmute(longitude, latitude, source = "legacy_ICA_undated")

campaign <- function(sheet, header_row, label) {
  d <- read_excel(file.path(RAW, "Bactericera_25_26.xlsx"), sheet = sheet,
                  col_names = FALSE, skip = header_row + 1)
  # columns 42, 43, 45 (1-based) hold latitude, longitude and the diagnostic result
  tibble(latitude = clean_num(d[[42]]), longitude = clean_num(d[[43]]), res = d[[45]]) |>
    filter(is_positive(res)) |> select(longitude, latitude) |> tidyr::drop_na() |>
    mutate(source = label)
}
c25 <- campaign("2025", 5, "field_campaign_2025")
c26 <- campaign("2026", 3, "field_campaign_2026")

boy <- read_excel(file.path(RAW, "presencia bacteriera boyaca.xlsx"))[[1]] |>
  na.omit() |> str_split("\\s+") |>
  map(~ .x[!tolower(.x) %in% c("asnm", ",", "")]) |>
  keep(~ length(.x) >= 2) |>
  map_dfr(~ tibble(latitude = clean_num(.x[1]), longitude = clean_num(.x[2]))) |>
  mutate(source = "regional_report_Boyaca")

pdf <- paste(pdftools::pdf_text(file.path(RAW, "R5626M0000048 B. cockerelli.pdf")), collapse = " ") |>
  str_squish()
lat_s <- str_match_all(pdf, "Latitud:.{0,250}?(-?\\s?0?\\d{1,2}[.,]\\d{3,})")[[1]][, 2]
lon_s <- str_match_all(pdf, "Longitud:.{0,250}?(-?\\s?0?\\d{1,2}[.,]\\d{3,})")[[1]][, 2]
n <- min(length(lat_s), length(lon_s))
rep_pdf <- tibble(latitude = clean_num(gsub(" ", "", lat_s[seq_len(n)])),
                  longitude = -abs(clean_num(gsub(" ", "", lon_s[seq_len(n)]))),
                  source = "ICA_technical_report")

all <- bind_rows(legacy, c25, c26, boy, rep_pdf) |> tidyr::drop_na(longitude, latitude) |>
  filter(between(longitude, -82, -66), between(latitude, -5, 14))
message("raw records: ", nrow(all))
k <- CFG$occurrences$dedup_decimals
all <- all |> distinct(round(longitude, k), round(latitude, k), .keep_all = TRUE) |>
  select(longitude, latitude, source)
message("after de-duplication: ", nrow(all))
col <- sf::st_read(P$colombia, quiet = TRUE) |> sf::st_transform(4326)
pts <- sf::st_as_sf(all, coords = c("longitude", "latitude"), crs = 4326, remove = FALSE)
inside <- lengths(sf::st_within(pts, col)) > 0
message("inside Colombia: ", sum(inside), " | outside: ", sum(!inside))
out <- all[inside, ] |> mutate(record_id = sprintf("BC%04d", row_number()), .before = 1)
readr::write_csv(out, P$occ)
