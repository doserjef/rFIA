carbonSAE <- function(polys, years, pool, uncertainty, version) {
  
  # Initial checks --------------------------------------------------------
  if (missing(polys)) {
    stop("polys (polygons representing the areas of interest for SAE) must be specified")
  }
  if (missing(years)) {
    stop("years for which carbon estimates are desired must be specified")
  }
  # Check if years is a valid year
  # NOTE: the currently valid years are hardcoded in and must be updated 
  #       anytime the underlying SAE models are run. 
  if (sum(!(years %in% 2002:2024)) > 0) {
    stop("currently valid prediction years are 2002-2024")
  }
  # Check carbon pool is supported and get code that is used in file names. 
  if (missing(pool)) {
    stop("the carbon pool must be specified. Supported pools are: 'aboveground live', 'belowground live', 'dead wood', 'litter', 'soil organic'")  
  }
  if (!(tolower(pool) %in% c("aboveground live", "belowground live", "dead wood", "litter", 
                    "soil organic"))) {
    stop("the specified pool is not valid. Supported pools are: 'aboveground live', 'belowground live', 'dead wood', 'litter', 'soil organic'")
  }
  pool_code <- dplyr::case_when(tolower(pool) == "aboveground live" ~ "agc", 
                                tolower(pool) == "belowground live" ~ "bgc", 
                                tolower(pool) == "dead wood" ~ "dwc", 
                                tolower(pool) == "litter" ~ "lc", 
                                tolower(pool) == "soil organic" ~ "soc")
  # Check uncertainty
  if (missing(uncertainty)) {
    stop("uncertainty (TRUE or FALSE) must be specified")  
  }
  if (!(uncertainty %in% c(TRUE, FALSE))) {
    stop("value for uncertainty is not valid. Please set it to TRUE if uncertainty estimates are desired or FALSE if they are not desired.")
  }
  # Warn about estimates in the early years (prior to 2007)
  if (any(years < 2007)) {
    message("estimates in early years (2002-2006) should be used with caution, particularly in the Pacific Northwest, Rocky Mountain, and parts of the Northern (Midwest and Great Plains) regions.\n")
  }
 
  # Determine USFS region -------------------------------------------------
  # One value per polygon: northern, southern, rockymount, or pacificnw. 
  region <- getPolyRegion(polys)
  # Warn about estimates in the later years (2022 and beyond) in the western regions
  if (any(years >= 2022) && any(region %in% c("pacificnw", "rockymount"))) {
    message("estimates in later years (2022 and beyond) should be used with caution in the Pacific Northwest and Rocky Mountain regions.\n")
  }

  # Set up GDAL config ----------------------------------------------------
  # This must happen before the COGs are opened with terra::rast(), otherwise 
  # GDAL probes the bucket for sidecar files (.aux.xml, .ovr, etc.), which 
  # produces extra HTTP requests and 403 warnings.

  # Get current GDAL config settings and store for later after function is done.
  old_config <- terra::getGDALconfig(c("GDAL_DISABLE_READDIR_ON_OPEN", 
                                       "CPL_VSIL_CURL_ALLOWED_EXTENSIONS",
                                       "GDAL_HTTP_USERAGENT"))
  
  # Set GDAL settings to behave well for remote COGs, and then restore on exit.
  # The user agent identifies rFIA requests (and the package version) in the 
  # bucket access logs. 
  terra::setGDALconfig(c("GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR", 
                         "CPL_VSIL_CURL_ALLOWED_EXTENSIONS=.tif",
                         paste0("GDAL_HTTP_USERAGENT=rFIA/", 
                                utils::packageVersion("rFIA"))))
  on.exit(terra::setGDALconfig(names(old_config), old_config), add = TRUE)

  # Establish path and subroutine for referencing correct COGs. -----------  
  base_url <- "https://ncsu-sefs-lab-fia-carbon.s3.amazonaws.com/cog/"
  carbon_path <- function(region, pool_code, year, version, uncertainty) {
    # TODO: version is currently a no-op. 
    if (uncertainty) {
      paste0("/vsicurl/", base_url, region, "/", year, "/usca26_", pool_code, "_",
             region, "_region_", year, "_draws.tif")
    } else {
      paste0("/vsicurl/", base_url, region, "/", year, "/usca26_", pool_code, "_",
             region, "_region_", year, "_mean.tif")
    }
  }
  if (uncertainty) {
    # Need to use the full posteriors
    n_bands <- 100 
  } else {
    # Can get an SAE just from the pixel-wise means 
    n_bands <- 3
  }

  # Extract the estimates -------------------------------------------------

  # TODO: see if there are any speed up possibilities with the uncertainty. 
  # Convert to sf to have one row per polygon, regardless of whether the polygons 
  # are supplied as sf, sfc, or terra objects. 
  polys <- sf::st_as_sf(polys)
  out_crs <- NULL
  # Each region has its own set of COGs, so extract separately for each region.
  out_small <- lapply(unique(region), function(reg) {
    indx <- which(region == reg)
    # Reference the correct COGs to be partially read in later
    r <- terra::rast(vapply(years, function(y) carbon_path(reg, pool_code, y, version, uncertainty), ""))
    # Layer names are "<year>__<band>" so they can be split apart after extraction
    names(r) <- paste(rep(years, each = n_bands), names(r), sep = "__")
    # The output polygons are returned in the CRS of the first region's COGs
    if (is.null(out_crs)) {
      out_crs <<- terra::crs(r)
    }
    # Project user-supplied polygons to the COG CRS.  
    polys_reg <- terra::project(terra::vect(polys[indx, ]), terra::crs(r))
    # Crop the raster to the current polygons. This will only fetch the tiles that
    # overlap the given box. No mask is needed: exact_extract() weights each
    # pixel by the fraction of it covered by the polygon, so pixels outside the
    # polygon do not contribute.
    r <- terra::crop(r, polys_reg)
    polys_reg <- sf::st_as_sf(polys_reg)
    if (uncertainty) {
      # Extract the pixel values once and compute, for each band, the coverage-
      # weighted sum of the pixel values and the coverage-weighted number of
      # non-zero pixels. NA pixels (no data) are not counted in either.
      band_names <- names(r)
      vals <- exactextractr::exact_extract(r, polys_reg, progress = FALSE)
      vals <- lapply(vals, function(df) {
        m <- as.matrix(df[, band_names, drop = FALSE])
        w <- df$coverage_fraction
        c(colSums(m * w, na.rm = TRUE), colSums((m != 0) * w, na.rm = TRUE))
      })
      vals <- as.data.frame(do.call(rbind, vals))
      names(vals) <- c(paste0("sum.", band_names), paste0("nonzero.", band_names))
    } else {
      # Extract the sum of each of the bands.
      vals <- exactextractr::exact_extract(r, polys_reg, fun = "sum", progress = FALSE)
    }
    # Convert pixel sums to totals by multiplying by the area of a pixel (acres).
    # With uncertainty, pixel values are carbon per acre, so sum * pixel area is 
    # total carbon, and the number of non-zero (i.e., forest) pixels * pixel area 
    # is total forest area. Without uncertainty, the sum of s12_carbon (carbon
    # per acre) * pixel area is total carbon, and the sum of s1_prob 
    # (probability of forest) * pixel area is total forest area. 
    vals <- vals * pixelAcres(r)
    # Row of the polygon in the user-supplied polys
    vals$polyID <- indx
    vals
  })
  out_small <- dplyr::bind_rows(out_small)
  polys <- sf::st_as_sf(terra::project(terra::vect(polys), out_crs))

  # Convert to long format: one row per polygon and year, with a column for 
  # each band (stage). Extracted column names are "<fun>.<year>__<band>".
  out_small <- out_small %>%
    tidyr::pivot_longer(cols = -polyID,
                        names_to = c("fun", "YEAR", "band"),
                        names_pattern = "^(.+?)\\.(\\d{4})__(.+)$") %>%
    dplyr::mutate(YEAR = as.integer(YEAR))
  if (uncertainty) {
    # Each band is a posterior draw. Calculate carbon per forest acre for each 
    # draw, then summarize each quantity across draws with the posterior mean 
    # and the bounds of the 95% credible interval (2.5% and 97.5% quantiles). 
    # Draws with no forest have an undefined CARB_ACRE and are dropped from 
    # its summary. 
    out_small <- out_small %>%
      tidyr::pivot_wider(names_from = fun, values_from = value) %>%
      dplyr::mutate(CARB_ACRE = dplyr::if_else(nonzero > 0, sum / nonzero, NA_real_)) %>%
      dplyr::rename(CARB_TOTAL = sum, AREA_TOTAL = nonzero) %>%
      dplyr::group_by(polyID, YEAR) %>%
      dplyr::summarize(dplyr::across(c(CARB_ACRE, CARB_TOTAL, AREA_TOTAL), 
                                     list(MEAN = \(x) if (all(is.na(x))) NA_real_ else mean(x, na.rm = TRUE), 
                                          LOWER = \(x) stats::quantile(x, 0.025, na.rm = TRUE, names = FALSE), 
                                          UPPER = \(x) stats::quantile(x, 0.975, na.rm = TRUE, names = FALSE)), 
                                     .names = "{.col}_{.fn}"),
                       .groups = "drop") %>%
      dplyr::rename(CARB_ACRE = CARB_ACRE_MEAN, CARB_TOTAL = CARB_TOTAL_MEAN, 
                    AREA_TOTAL = AREA_TOTAL_MEAN) %>%
      dplyr::arrange(polyID, YEAR)
  } else {
    # Bands of the mean COGs are the pixel-wise posterior means of each stage:
    #   s1_prob: probability of forest (Stage 1)
    #   s2_carbon: carbon per acre given forest (Stage 2)
    #   s12_carbon: carbon per acre (Stage 1 x Stage 2)
    # Carbon per forest acre is the ratio of the totals. 
    if (!all(c("s1_prob", "s12_carbon") %in% out_small$band)) {
      stop("the carbon COGs do not contain the expected s1_prob and s12_carbon bands")
    }
    out_small <- out_small %>%
      dplyr::select(-fun) %>%
      tidyr::pivot_wider(names_from = band, values_from = value) %>%
      dplyr::transmute(polyID, YEAR,
                       CARB_ACRE = dplyr::if_else(s1_prob > 0, s12_carbon / s1_prob, 0),
                       CARB_TOTAL = s12_carbon,
                       AREA_TOTAL = s1_prob) %>%
      dplyr::arrange(polyID, YEAR)
  }
  out <- cbind(polys[out_small$polyID, ], dplyr::select(out_small, -polyID))
  rownames(out) <- NULL
  
  return(out)
}
