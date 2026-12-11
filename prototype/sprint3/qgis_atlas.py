"""
Build the sprint 3 map project and a palika atlas INSIDE QGIS (3.28 or newer).

How to run: QGIS -> Plugins -> Python Console -> Show Editor -> open this file -> Run.
It loads the layers, styles them, and creates a print layout called "Palika atlas" with one
page per palika. Then: Project -> Layouts -> Palika atlas -> Atlas -> Export Atlas as Images/PDF.

"""
import os

from qgis.core import (QgsCoordinateReferenceSystem, QgsLayoutExporter, QgsLayoutItemLabel,
                       QgsLayoutItemLegend, QgsLayoutItemMap, QgsLayoutItemScaleBar,
                       QgsLayoutPoint, QgsLayoutSize, QgsPrintLayout, QgsProject,
                       QgsRasterLayer, QgsUnitTypes, QgsVectorLayer, QgsGraduatedSymbolRenderer,
                       QgsStyle, QgsSymbol, QgsSingleSymbolRenderer)
from qgis.PyQt.QtGui import QColor

# ---- change this to where the prototype folder is on your laptop ------------------------
PROTO = os.path.expanduser("~/thesis/prototype")
S3 = os.path.join(PROTO, "outputs", "sprint3")
PALIKAS = os.path.join(os.path.dirname(PROTO), "data", "local_level", "local_level.shp")
MUTM84 = ("+proj=tmerc +lat_0=0 +lon_0=84 +k=0.9999 +x_0=500000 +y_0=0 "
          "+a=6377276.345 +rf=300.8017 +towgs84=293.17,726.18,245.36,0,0,0,0 +units=m +no_defs")

project = QgsProject.instance()
project.setCrs(QgsCoordinateReferenceSystem("EPSG:32645"))


def add_vector(path, name, layer=None):
    uri = f"{path}|layername={layer}" if layer else path
    lyr = QgsVectorLayer(uri, name, "ogr")
    if not lyr.isValid():
        raise RuntimeError(f"could not load {uri}")
    project.addMapLayer(lyr)
    return lyr


# rasters: one GeoTIFF per palika, band 1 = DEM, band 3 = flood zone
for f in sorted(os.listdir(os.path.join(S3, "rasters"))):
    r = QgsRasterLayer(os.path.join(S3, "rasters", f), f.replace("_water.tif", " rasters"))
    if r.isValid():
        project.addMapLayer(r)

# palika boundaries, with the Everest datum fix
pal = add_vector(PALIKAS, "palikas")
pal.setCrs(QgsCoordinateReferenceSystem.fromProj(MUTM84))
pal.setSubsetString("upper(\"DISTRICT\") = 'GORKHA'")
sym = QgsSymbol.defaultSymbol(pal.geometryType())
sym.symbolLayer(0).setFillColor(QColor(0, 0, 0, 0))
sym.symbolLayer(0).setStrokeColor(QColor("black"))
sym.symbolLayer(0).setStrokeWidth(0.6)
pal.setRenderer(QgsSingleSymbolRenderer(sym))

gpkg = os.path.join(S3, "gorkha_water.gpkg")
catch = add_vector(gpkg, "catchments", "catchments")
cmd = add_vector(gpkg, "irrigable cropland", "command_areas")
cmd.renderer().symbol().setColor(QColor("#3a9e3a"))
schemes = add_vector(gpkg, "schemes (kW)", "schemes")
schemes.setSubsetString("\"feasible\" = 1")
line = QgsSymbol.defaultSymbol(schemes.geometryType())
line.setWidth(1.2)
renderer = QgsGraduatedSymbolRenderer("kw")
renderer.setSourceSymbol(line)
renderer.setSourceColorRamp(QgsStyle().defaultStyle().colorRamp("YlOrRd"))
renderer.updateClasses(schemes, QgsGraduatedSymbolRenderer.EqualInterval, 5)
schemes.setRenderer(renderer)

# ---- print layout with an atlas over the palikas ------------------------------------------
manager = project.layoutManager()
old = manager.layoutByName("Palika atlas")
if old:
    manager.removeLayout(old)
layout = QgsPrintLayout(project)
layout.initializeDefaults()                     # one A4 landscape page
layout.setName("Palika atlas")
manager.addLayout(layout)

m = QgsLayoutItemMap(layout)
m.attemptMove(QgsLayoutPoint(10, 20, QgsUnitTypes.LayoutMillimeters))
m.attemptResize(QgsLayoutSize(200, 180, QgsUnitTypes.LayoutMillimeters))
m.setAtlasDriven(True)
m.setAtlasScalingMode(QgsLayoutItemMap.Auto)
m.setAtlasMargin(0.08)
layout.addLayoutItem(m)

title = QgsLayoutItemLabel(layout)
title.setText("[% \"UNIT_NAME\" %]: micro-hydro and irrigation screening")
title.setFont(title.font())
title.attemptMove(QgsLayoutPoint(10, 6, QgsUnitTypes.LayoutMillimeters))
title.attemptResize(QgsLayoutSize(270, 12, QgsUnitTypes.LayoutMillimeters))
layout.addLayoutItem(title)

legend = QgsLayoutItemLegend(layout)
legend.setLinkedMap(m)
legend.attemptMove(QgsLayoutPoint(215, 20, QgsUnitTypes.LayoutMillimeters))
layout.addLayoutItem(legend)

bar = QgsLayoutItemScaleBar(layout)
bar.setStyle("Single Box")
bar.setLinkedMap(m)
bar.applyDefaultSize()
bar.attemptMove(QgsLayoutPoint(10, 202, QgsUnitTypes.LayoutMillimeters))
layout.addLayoutItem(bar)

atlas = layout.atlas()
atlas.setCoverageLayer(pal)
atlas.setPageNameExpression("\"UNIT_NAME\"")
atlas.setEnabled(True)

out = os.path.join(S3, "qgis_atlas")
os.makedirs(out, exist_ok=True)
atlas.setFilenameExpression(f"'{out}/' || \"UNIT_NAME\"")
result, err = QgsLayoutExporter.exportToImage(atlas, out + "/", "png",
                                              QgsLayoutExporter.ImageExportSettings())
print("atlas exported to", out, "" if result == QgsLayoutExporter.Success else err)
