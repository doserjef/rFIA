\name{carbonSAE}
\alias{carbonSAE}
\title{Estimate annual forest carbon by pool for small areas of interest using model-based inference}

\description{
\bold{NOTE: this function is in active development and should be used cautiously}. Generates model-based estimates of forest area, total forest carbon, and carbon per acre of forestland for user-defined small areas of interest. Estimates come from a two-stage hierarchical Bayesian model. The first stage of the model predicts the probability a given pixel is forested based on tree canopy cover, temperature, precipitation, and the amount of developed land within the pixel. The second stage estimates the amount of carbon in forested pixels based on canopy cover, climate, recent disturbance, and seasonal patters in Landsat imagery. Models were fit separately across the four FIA regions (Pacific Northwest, Rocky Mountain, Northern, Southern). Models included numerous forms of spatio-temporal random effect structures.  
}

\usage{
carbonSAE(polys, years, pool, uncertainty, version)
}

\arguments{
  \item{polys}{\code{sf} or \code{terra} object corresponding to the areal units for which estimates of forest carbon are desired. Note that the polygons will be reprojected to match the underlying projection used when generating the model-based estimates.}

\item{years}{a numeric vector indicating the years for which an estimate is desired. Valid years are 2002-2024, although some years may not be available for certain regions. Estimates in early years (2002-2006) should be used with caution, particularly in the Pacific Northwest, Rocky Mountain, and parts of the Northern (Midwest and Great Plains) regions. Estimates in later years (2022 and beyond) should also be used with caution in the Pacific Northwest and Rocky Mountain regions. A message is given when an estimate is requested for any of these situations.}

  \item{pool}{The specific carbon pool for which estimates are desired. Valid options include "aboveground live", "belowground live", "dead wood", "litter", and "soil organic". Currently, the function only supports estimates for aboveground live carbon, with support for other pools being added in the first half of 2027.}

  \item{uncertainty}{logical; if \code{TRUE}, estimates will be generated along with a 95\% credible interval to represent uncertainty in the estimate. If \code{FALSE}, only a point estimate will be returned. If uncertainty is not desired or needed, set \code{uncertainty = FALSE} as this will substantially reduce run time.}

  \item{version}{Currently a no-op. Support for this argument will be added as new versions of the model are implemented.}
}

\details{

\strong{Estimation Details}

Estimates come from a two-stage hierarchical Bayesian model implemented with the \code{stLMM} R package. The model is fit in two stages, where the first stage of the model predicts the probability that a given location is forested (based on the FIA definition of forestland described below), while the second stage predicts the amount of forest carbon at sites that are predicted to be forestland. Stage 1 predicts probability of forest based on tree canopy cover, temperature, precipitation, and the share of developed land. Stage 2 predicts carbon per acre based on canopy cover, climate, recent disturbance, and seasonal patterns in Landsat imagery. Effects of canopy cover and climate variables are estimated as random effects by ecological section, allowing for regional differences in these relationships. The model also includes multiple spatial and space-time random effects that account for additional patterns that may not be captured by the covariates.  

\strong{Definition of forestland}

Our definition of forestland follows the definition used by the United States Forest Service Forest Inventory and Analysis Program. Forest land must have at least 10-percent canopy cover by live tally trees of any size, including land that formerly had such tree cover and that will be naturally or artificially regenerated. Forest land includes transition zones, such as areas between heavily forest and non-forested lands that meet the mimium tree canopy cover and forest areas adjacent to urban and built-up lands. The minimum area for classification of forest land is 1 acre in size and 120 feet wide measured stem-to-stem from the outer-most edge. Roadside, streamside, and shelterbelt strips of trees must have a width of at least 120 feet and continuous length of at least 363 feet to qualify as forest land. Tree-covered areas in agricultural production settings, such as fruit orchards, or tree-covered areas in urban settings, such as city parks, are not considered forest land.

}

\value{
Dataframe/sf object. Each row corresponds to an estimate for an individual small area of interest in a given year. The number of rows is equal to the number of polygons sent into the \code{polys} argument times the number of years (\code{years}) for which estimates were requested.

\itemize{
      \item{\strong{YEAR}: year for which estimate was obtained}
      \item{\strong{CARB_ACRE}: estimate of forest carbon per acre (metric tonnes/acre) of forestland}
      \item{\strong{CARB_ACRE_LOWER}: lower bound of the 95\% credible interval for the estimate of forest carbon per acre of forestland (metric tonnes/acre). Only provided when \code{uncertainty = TRUE}.}
      \item{\strong{CARB_ACRE_UPPER}: upper bound of the 95\% credible interval for the estimate of forest carbon per acre of forestland (metric tonnes/acre). Only provided when \code{uncertainty = TRUE}.}
      \item{\strong{CARB_TOTAL}: estimate of total forest carbon (metric tonnes) across the small area of interest}
      \item{\strong{CARB_TOTAL_LOWER}: lower bound of the 95\% credible interval for the estimate of total forest carbon (metric tonnes). Only provided when \code{uncertainty = TRUE}.}
      \item{\strong{CARB_TOTAL_UPPER}: upper bound of the 95\% credible interval for the estimate of total forest carbon (metric tonnes). Only provided when \code{uncertainty = TRUE}.}
      \item{\strong{AREA_TOTAL}: estimate of total forested area (acres) within the small area of interest}
      \item{\strong{AREA_TOTAL_LOWER}: lower bound of the 95\% credible interval for the estimate of total forestland (acres). Only provided when \code{uncertainty = TRUE}.}
      \item{\strong{AREA_TOTAL_UPPER}: upper bound of the 95\% credible interval for the estimate of total forestland (acres). Only provided when \code{uncertainty = TRUE}.}
      }
}

\references{
rFIA website: \url{https://doserlab.com/files/rfia/}

Stanke, H., Finley, A. O., Weed, A. S., Walters, B. F., & Domke, G. M. (2020). rFIA: An R package for estimation of forest attributes with the US Forest Inventory and Analysis database. Environmental Modelling & Software, 127, 104664.
}

\author{
Jeffrey W. Doser, Michelle Pretorius
}

\examples{
# Generate aboveground live carbon estimate for Yamhill County Oregon 
# without uncertainty estimation in 2021.
ests <- carbonSAE(yamhill, years = 2021, pool = "aboveground live",
                  uncertainty = FALSE)
ests
}
