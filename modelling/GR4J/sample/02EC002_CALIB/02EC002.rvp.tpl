# --------------------------------------------
# Raven classed parameter file (.rvp)
# Automated GR4J build for station 02EC002: BLACK RIVER NEAR WASHAGO
# Forced using ORMGP CDS.
# written by M. Marchildon 2026-01-23 17:05:30
# using pyRaven builder
# Raven version: 3.8
# --------------------------------------------

# class definitions:
# -----------------------
:SoilClasses
  SOIL_PROD
  SOIL_ROUT
  SOIL_TEMP
  SOIL_GW
:EndSoilClasses

# soil profile definition (horizon depths in metres)
:SoilProfiles
  soilclass          4  SOIL_PROD        x1  SOIL_ROUT       0.3  SOIL_TEMP       1.0  SOIL_GW       1.0
:EndSoilProfiles

:VegetationClasses
 :Attributes                   MAX_HT   MAX_LAI  MAX_LEAF_COND
 :Units                             m      none       mm_per_s
  vegclass                        0.0       0.0            0.0
:EndVegetationClasses

:LandUseClasses
 :Attributes                     IMPERM  FOREST_COV
 :Units                            frac        frac
  luclass                          0.00        0.00
:EndLandUseClasses


# global parameters:
# -----------------------
:GlobalParameter RAINSNOW_TEMP     -100

# soil zone parameters:
:SoilParameterList
 :Parameters           POROSITY      GR4J_X2      GR4J_X3
 :Units                    none         mm/d           mm
  [DEFAULT]                 1.0           x2           x3
:EndSoilParameterList


# land use parameters:
:LandUseParameterList
 :Parameters           GR4J_X4  MELT_FACTOR
 :Units                      d       mm/d/K
  [DEFAULT]                 x4          3.5
:EndLandUseParameterList

