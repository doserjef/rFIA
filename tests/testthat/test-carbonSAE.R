# Tests for the region lookup used in carbonSAE(). No network access needed. 
box <- function(lon, lat, d = 0.1) {
  sf::st_as_sfc(sf::st_bbox(c(xmin = lon - d, ymin = lat - d, xmax = lon + d, ymax = lat + d),
                            crs = sf::st_crs(4326)))
}

test_that("getPolyRegion() assigns each polygon to the correct region", {
  polys <- c(box(-75, 43), box(-79, 35.5), box(-105.5, 40), box(-122, 44),
             box(-100, 31), box(-100, 47))
  expected <- c("northern", "southern", "rockymountain", "pacificnw",
                "southern", "northern")
  expect_equal(rFIA:::getPolyRegion(polys), expected)
  # Same answer across input classes and coordinate reference systems
  polysSF <- sf::st_sf(id = seq_along(polys), geometry = polys)
  expect_equal(rFIA:::getPolyRegion(polysSF), expected)
  expect_equal(rFIA:::getPolyRegion(terra::vect(polysSF)), expected)
  expect_equal(rFIA:::getPolyRegion(sf::st_transform(polysSF, 5070)), expected)
})

test_that("getPolyRegion() errors for polygons that span regions", {
  # KS (northern) and OK (southern) border is at 37 degrees. 
  expect_error(rFIA:::getPolyRegion(box(-97, 37.05)), "1 \\(northern and southern\\)")
  expect_error(rFIA:::getPolyRegion(c(box(-97, 38), box(-97, 36.95))),
               "2 \\(southern and northern\\)")
  # carbonSAE() itself errors, prior to any remote access
  expect_error(rFIA:::carbonSAE(box(-97, 37.05), years = 2020, pool = "aboveground live",
                                 uncertainty = FALSE), "span multiple regions")
  # Slivers from mismatched boundaries don't trigger the error
  expect_no_error(reg <- rFIA:::getPolyRegion(box(-97, 37.0995)))
  expect_equal(reg, "northern")
})

test_that("getPolyRegion() errors for invalid input", {
  expect_error(rFIA:::getPolyRegion(c(box(-75, 43), box(0, 50))), "any USFS region.*: 2")
  # Models are CONUS only: AK, HI, PR
  expect_error(rFIA:::getPolyRegion(c(box(-150, 64), box(-155.5, 19.6), box(-66.5, 18.2))), 
               "conterminous US.*: 1, 2, 3")
  expect_error(rFIA:::getPolyRegion(sf::st_set_crs(box(-75, 43), NA)), "coordinate reference")
  expect_error(rFIA:::getPolyRegion(sf::st_sfc(sf::st_point(c(-75, 43)), crs = 4326)),
               "non-empty polygons")
})
