import argparse
import glob
import logging
import os
import shutil
import sys
import ignite
import numpy as np
import torch
import torch.nn as nn
from ignite.contrib.handlers import ProgressBar

import monai
from monai.metrics import DiceMetric
from monai.data import DataLoader
from monai.engines import SupervisedTrainer
from monai.handlers import CheckpointSaver, MeanDice, StatsHandler, ValidationHandler, LrScheduleHandler,CheckpointLoader,TensorBoardStatsHandler
from monai.inferers import SimpleInferer
from monai.losses import DiceLoss
from monai.inferers import sliding_window_inference
from monai.transforms import (
    AsDiscreted,
    Activations,
    AsDiscrete,
    AsChannelFirstd,
    Compose,
    LoadImaged,
    AddChanneld,
    CropForegroundd,
    Spacingd,
    Orientationd,
    SqueezeDimd,
    SpatialPadd,
    MapTransform,
    Resized,
    NormalizeIntensityd,
    RandCropByPosNegLabeld,
    RandZoomd,
    CastToTyped,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    RandFlipd,
    ToTensord,
)
from monai.utils import first, set_determinism
from monai.metrics import compute_meandice
set_determinism(seed=0)
train_idx = ['586', '653', '249', '820', '1089', '1493', '1746', '1161', '720', '953', '2243', '2196', '1408', '1012', '1635', '2203', '147', '292', '688', '913', '1448', '1806', '1675', '1052', '1387', '613', '988', '209', '860', '2298', '1975', '1520', '1307', '2283', '608', '993', '435', '1786', '1274', '1453', '1049', '21', '289', '693', '361', '546', '908', '2025', '2218', '1413', '2065', '2258', '61', '321', '948', '1347', '1560', '1092', '1488', '648', '187', '2116', '2140', '2295', '985', '204', '1536', '1311', '1890', '377', '550', '2033', '1262', '77', '510', '337', '1405', '1222', '1638', '244', '463', '191', '2100', '1351', '1576', '1084', '1177', '478', '1239', '1850', '1004', '1623', '945', '2068', '2255', '1279', '1810', '1663', '1391', '2028', '2215', '776', '151', '284', '1963', '1137', '876', '166', '741', '932', '1827', '1469', '1654', '1581', '632', '841', '228', '1954', '1727', '380', '672', '3', '268', '1295', '1140', '1767', '2262', '972', '1867', '1429', '1614', '1033', '1432', '1994', '1028', '881', '40', '300', '1541', '2137', '781', '1326', '1501', '233', '414', '2177', '1180', '1255', '2239', '929', '340', '56', '316', '531', '1424', '1982', '1619', '2121', '265', '797', '1370', '1298', '225', '402', '1959', '1330', '1517', '571', '356', '1464', '1243', '1258', '1065', '1642', '170', '757', '482', '924', '1731', '624', '96', '857', '419', '817', '459', '2307', '1871', '1218', '1999', '2049', '2274', '964', '477', '250', '839', '185', '1562', '1345', '1090', '63', '504', '1236', '1411', '2027', '23', '691', '363', '1784', '1451', '1276', '437', '879', '2154', '2281', '1305', '1884', '1539', '1977', '1123', '862', '1050', '1677', '1385', '38', '762', '290', '378', '911', '1844', '1637', '2241', '78', '338', '951', '1937', '1163', '1744', '584', '822', '607', '1308', '1961', '1712', '153', '286', '907', '2217', '1789', '1812', '1661', '2257', '947', '1852', '1006', '592', '647', '188', '2119', '1348', '1921', '1487', '1175', '1752', '589', '246', '1407', '108', '512', '1792', '1447', '1260', '2031', '552', '375', '1313', '1534', '1709', '1892', '206', '421', '2142', '2297', '758', '342', '565', '1182', '1470', '1598', '99', '231', '1503', '1324', '1119', '399', '271', '2308', '1364', '1543', '2046', '883', '1430', '1217', '1996', '1865', '1031', '898', '124', '703', '970', '2260', '1916', '1558', '1297', '1765', '1142', '2313', '1', '803', '1518', '1102', '2086', '1199', '1656', '1071', '1583', '2220', '743', '19', '496', '359', '132', '715', '528', '2276', '1873', '2138', '2305', '394', '666', '1900', '1369', '1154', '94', '855', '2090', '1940', '1329', '1114', '755', '172', '568', '1833', '1640', '1067', '1595', '14', '169', '354', '573', '2010', '1728', '2163', '400', '1372', '1555', '1680', '1768', '440', '1868', '1426', '1201', '1980', '895', '54', '533', '314', '1529', '1133', '1714', '601', '872', '1814', '1667', '2211', '280', '28', '772', '368', '901', '1854', '1000', '1627', '115', '732', '328', '941', '2184', '2251', '1569', '1927', '1173', '641', '594', '832', '240', '467', '1080', '1572', '1168', '2077', '729', '73', '33', '769', '554', '681', '1794', '2144', '427', '200', '869', '1315', '1894', '1128', '1343', '1564', '1759', '256', '2112', '1417', '1859', '2061', '65', '118', '325', '1819', '1398', '158', '365', '542', '697', '2021', '1524', '1303', '1719', '2287', '997', '216', '617', '864', '1318', '1971', '1899', '1125', '2207', '764', '143', '559', '917', '1671', '724', '519', '2192', '2247', '1842', '1016', '1631', '2109', '582', '198', '824', '1931', '1497', '1875', '1606', '1021', '2270', '49', '713', '134', '888', '960', '309', '1152', '1775', '1287', '660', '788', '813', '2303', '1946', '1735', '1112', '853', '92', '1835', '1593', '1061', '1646', '174', '753', '920', '2230', '2016', '748', '352', '1460', '1247', '1588', '848', '406', '1334', '1513', '2125', '2318', '389', '793', '808', '1553', '1374', '1149', '893', '312', '535', '1986', '1838', '1476', '1251', '1184', '2000', '179', '563', '344', '1505', '237', '1690', '1778', '785', '1878', '1211', '1436', '1990', '139', '44', '304', '523', '2266', '122', '976', '538', '1863', '1610', '676', '7', '805', '1910', '1379', '1763', '1291', '2080', '636', '84', '1950', '1723', '1104', '490', '162', '936', '578', '1823', '1585', '1077', '1650', '1317', '1530', '1896', '425', '1443', '1264', '1796', '2035', '2208', '299', '31', '918', '683', '1403', '1019', '331', '516', '2248', '1082', '1570', '1357', '1498', '2106', '658', '197', '465', '596', '259', '830', '2320', '1099', '1171', '1756', '2186', '2253', '730', '943', '1625', '1002', '157', '770', '698', '1816', '1397', '1665', '2288', '998', '603', '870', '1167', '1740', '1495', '655', '468', '826', '1229', '1840', '2078', '2190', '726', '101', '955', '1269', '1381', '294', '141', '766', '915', '2038', '2205', '1973', '1700', '1127', '615', '428', '866', '995', '214', '1301', '1968', '1880', '2023', '27', '540', '1455', '1272', '1668', '327', '500', '1232', '1628', '2110', '181', '473', '254', '1341', '1928', '1205', '1038', '1984', '2269', '50', '891', '979', '537', '310', '1376', '8', '679', '791', '263', '444', '2127', '1462', '1190', '1078', '10', '939', '350', '577', '2014', '2232', '751', '176', '1837', '1479', '1644', '1063', '238', '2094', '1944', '1110', '1737', '2301', '662', '390', '811', '1904', '1777', '1150', '1285', '136', '2272', '1877', '1439', '1604', '1821', '1248', '1587', '1652', '1075', '2019', '747', '1106', '1721', '634', '2082', '1689', '1146', '1293', '674', '807', '1208', '1612', '707', '2059', '2264', '2042', '521', '306', '1434', '1609', '1992', '275', '452', '1692', '1547', '1288', '412', '235', '1949', '489', '346', '2002', '1253', '1474', '1186', '1649', '276', '451', '1779', '1691', '2041', '522', '138', '1991', '1879', '1437', '1210', '562', '2001', '1185', '1839', '1477', '2172', '236', '1504', '1323', '1105', '1722', '1951', '1338', '85', '844', '637', '1076', '1584', '1822', '2227', '744', '163', '1862', '977', '539', '123', '1290', '1145', '1911', '1378', '2314', '804', '385', '6', '93', '621', '2097', '1113', '1734', '1947', '921', '348', '752', '1647', '1592', '1834', '961', '308', '889', '135', '2271', '1020', '1607', '2302', '789', '393', '661', '1286', '1153', '1549', '1148', '1375', '1687', '809', '260', '792', '388', '2319', '2124', '1987', '1421', '313', '892', '53', '1589', '1246', '1461', '353', '574', '13', '2017', '1108', '1512', '1335', '2164', '88', '407', '220', '2020', '543', '364', '159', '1399', '1783', '1456', '1271', '1818', '996', '2153', '2286', '1883', '1302', '1525', '2113', '470', '257', '598', '324', '503', '2188', '2060', '1231', '1416', '1858', '1630', '1843', '2193', '725', '102', '1164', '1743', '1359', '1930', '825', '199', '656', '2108', '1703', '1898', '1970', '865', '616', '1057', '1670', '1382', '1798', '1803', '558', '916', '142', '765', '297', '2206', '2185', '329', '940', '1626', '1855', '833', '640', '2323', '1480', '1172', '1568', '873', '1715', '1132', '1528', '1966', '369', '900', '154', '773', '281', '1041', '1666', '1795', '1440', '2036', '680', '555', '768', '32', '1129', '1314', '1533', '201', '868', '2145', '2290', '1169', '1573', '1081', '466', '241', '828', '194', '1227', '1400', '332', '515', '72', '728', '2076', '387', '2316', '1147', '2265', '2058', '975', '121', '1988', '1860', '1209', '935', '161', '746', '493', '2225', '2018', '1074', '1820', '1249', '2083', '408', '635', '1107', '1948', '1321', '1506', '234', '2098', '1648', '1187', '1475', '560', '347', '1993', '1608', '1212', '1435', '307', '886', '47', '2043', '1361', '2130', '453', '274', '786', '405', '2166', '1337', '2228', '2015', '938', '576', '1079', '1191', '1463', '1244', '311', '536', '51', '2268', '1985', '1204', '1423', '445', '262', '790', '9', '1377', '1685', '1284', '1151', '1776', '1905', '279', '391', '663', '1605', '1022', '1876', '1438', '2273', '963', '710', '137', '1062', '1645', '1836', '923', '177', '750', '485', '1736', '239', '623', '2039', '767', '140', '295', '1672', '1268', '1801', '429', '867', '1126', '1972', '827', '581', '1494', '1741', '1166', '1932', '954', '100', '727', '2191', '1632', '1841', '1629', '1414', '501', '326', '66', '1567', '1929', '1300', '2151', '2284', '432', '215', '994', '1669', '1781', '1273', '1454', '694', '366', '541', '26', '517', '330', '959', '1402', '1225', '243', '196', '1499', '2147', '2292', '424', '203', '982', '1531', '1316', '682', '370', '557', '30', '2034', '1058', '1265', '1664', '1396', '1459', '1817', '2212', '699', '902', '771', '156', '283', '1130', '1717', '1964', '218', '602', '2289', '1482', '1757', '1170', '1924', '1098', '258', '831', '642', '1624', '1419', '942', '731', '2187', '1958', '1516', '2088', '403', '1242', '1465', '1197', '357', '570', '498', '2013', '1618', '1425', '1202', '2053', '530', '317', '57', '1299', '1683', '1918', '796', '264', '443', '2306', '458', '397', '1770', '1157', '1698', '1903', '131', '716', '2275', '1024', '1603', '1998', '1219', '925', '483', '756', '171', '1643', '1064', '1830', '1259', '418', '97', '625', '2093', '1117', '1730', '1943', '1766', '1915', '2310', '269', '2', '381', '1615', '1866', '1428', '700', '2263', '1580', '1072', '1826', '1468', '2223', '933', '740', '167', '1101', '1726', '840', '81', '2085', '2176', '415', '232', '628', '1500', '1327', '341', '566', '2238', '1254', '1473', '2278', '2045', '301', '41', '880', '1029', '1995', '1433', '1214', '780', '272', '455', '2136', '1695', '1367', '1540', '1639', '1223', '1404', '511', '76', '2072', '1350', '2101', '190', '462', '245', '1891', '1310', '1979', '422', '984', '2141', '1679', '1444', '1791', '2032', '551', '376', '684', '36', '904', '285', '150', '777', '2214', '1390', '1662', '1278', '439', '877', '604', '1136', '479', '837', '644', '591', '2327', '1176', '1751', '1484', '944', '737', '110', '1622', '1005', '1238', '1851', '1386', '1053', '1674', '1449', '1807', '912', '146', '761', '1707', '1120', '1974', '2299', '208', '989', '612', '1160', '1747', '1492', '1088', '1934', '248', '821', '652', '1634', '1013', '2197', '2242', '952', '106', '320', '949', '2064', '1008', '1235', '1412', '2117', '474', '253', '1489', '1093', '1561', '1346', '213', '2282', '2157', '1887', '1306', '1521', '2219', '909', '20', '1048', '1452', '1275', '1787', '1732', '1328', '2091', '627', '1594', '1066', '1832', '481', '173', '754', '2237', '1601', '2277', '967', '133', '1772', '1280', '1901', '1368', '814', '667', '395', '2304', '794', '441', '1769', '1554', '1373', '532', '128', '894', '1981', '1200', '2011', '572', '168', '15', '1829', '1467', '1240', '226', '401', '2162', '1333', '1514', '1697', '1365', '819', '457', '270', '398', '1431', '524', '43', '882', '1599', '1471', '1256', '2007', '564', '343', '1118', '1325', '859', '417', '2174', '2087', '842', '83', '1103', '1519', '931', '18', '165', '742', '1582', '1070', '1657', '1824', '1198', '2261', '971', '318', '702', '125', '58', '899', '1864', '799', '802', '671', '383', '2312', '1143', '1764', '1296', '1620', '508', '112', '735', '1753', '1486', '1349', '2325', '2118', '835', '593', '1888', '1134', '1309', '875', '606', '1392', '1660', '1047', '1813', '548', '287', '152', '374', '553', '149', '1389', '1446', '1808', '2296', '2143', '420', '207', '1893', '1535', '1312', '247', '460', '588', '1748', '1087', '1352', '1575', '2198', '2070', '334', '109', '74', '1221', '1848', '1450', '362', '778', '22', '2026', '1139', '1523', '1304', '436', '878', '990', '1179', '1091', '1563', '184', '838', '2328', '2115', '1410', '1237', '2066', '505', '322', '104', '723', '2195', '2240', '1636', '1845', '823', '650', '585', '1745', '1936', '863', '610', '1705', '1538', '1976', '763', '144', '39', '1676', '1051', '1805']
val_idx = ['107', '760', '1706', '37', '1790', '2326', '2180', '905', '1914', '701', '126', '527', '2044', '669', '273', '1472', '1068', '2052', '1919', '1682', '2012', '1196', '1659', '1942', '1902', '1771', '396', '2114', '1178', '722', '774', '734', '113', '509', '1621', '1086', '461', '193', '335', '2006', '1696', '382', '82', '930', '2236', '926', '2123', '2104', '373', '1266', '981', '2189', '1270', '1782', '1702', '657', '1742', '392', '2096', '620', '1192', '221', '446', '1686', '1420', '1738', '1545', '1362', '384', '2128', '2315', '1339', '202', '958', '2075', '242', '1483', '282', '903', '1458', '1965', '1014', '2245', '1673', '433', '2285', '1526', '1780', '1415', '1566', '1551', '223', '2229', '1591', '711', '962', '160', '934', '86', '305', '2231', '175', '1060', '749', '24', '217', '1565', '119', '1017', '2246', '1496', '583', '1124', '2250', '114', '1001', '29', '1815', '980', '4', '1034', '520', '1693', '222', '11', '2055', '678', '1228', '255', '180', '2022', '2249', '1571', '1083', '1442', '871', '999', '597', '1857', '1983', '1282', '2008', '673', '973', '1655', '1955', '229', '2005', '968', '205', '2254', '721', '649', '609', '714', '315', '1195', '1158', '1216', '303', '719', '2047', '1183', '98', '2221', '1853', '946', '2183', '2158', '62', '339', '1162', '379', '910']
patch_size = [192,192,56]	
batch_size = 4
spacing = [1.0, 1.0, 1.0]
n_classes = 4
max_epochs, lr = 5000, 1e-4
amp = True  # auto. mixed precision


def get_xforms(mode="train", keys=["image", "label"]):
    """returns a composed transform for train/val/infer."""

    xforms = [
        LoadImaged(keys),
        SqueezeDimd(keys=["image", "label"], dim=None),
        AddChanneld(keys=["image", "label"]),
        Spacingd(keys=["image", "label"], pixdim=spacing,
                 mode=("bilinear", "nearest")),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
       
    ]
    if mode != "infer":  
        xforms.extend([RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=patch_size,
            pos=1,
            neg=1,
            num_samples=20,
            image_key="image",
            image_threshold=0,
        )])
    # if mode == "infer":
    #     xforms.extend([Resized(keys=["image", "label"],mode=('nearest') ,spatial_size=[192,192,-1])])	

         

    xforms.extend([
            NormalizeIntensityd(keys=["image"], channel_wise=True),
            ToTensord(keys)])

    return monai.transforms.Compose(xforms)


def get_net():
    """returns a unet model instance."""

    net = monai.networks.nets.BasicUNet(
        dimensions=3,
        in_channels=1,
        out_channels=n_classes,
        features=(32, 32, 64, 128, 256, 32),
        dropout=0.1,
    )
    return net


def get_inferer(_mode=None):
    """returns a sliding window inference instance."""

    sw_batch_size, overlap = 2, 0.5
    inferer = monai.inferers.SlidingWindowInferer(
        roi_size=(192,192,56),
        sw_batch_size=sw_batch_size,
        overlap=overlap,
        mode="gaussian",
        padding_mode="constant",
    )
    return inferer


def train(data_folder=".", model_folder="runs"):
    """run a training pipeline."""
    keys = ["image", "label"]
    images = sorted(glob.glob(os.path.join(
        data_folder, "imagesTr", "*_0000.nii.gz")))
    labels = sorted(glob.glob(os.path.join(
        data_folder, "labelsTr", "*.nii.gz")))
    logging.info(
        f"training: image/label ({len(images)}) folder: {data_folder}")
    train_files = [{keys[0]: img, keys[1]: seg} for img, seg in zip(
        [os.path.join(data_folder, "imagesTr", case_id+"_0000.nii.gz") for case_id in train_idx], [os.path.join(data_folder, "labelsTr", case_id+".nii.gz") for case_id in train_idx])]
    val_files = [{keys[0]: img, keys[1]: seg} for img, seg in zip(
        [os.path.join(data_folder, "imagesTr", case_id+"_0000.nii.gz") for case_id in val_idx], [os.path.join(data_folder, "labelsTr", case_id+".nii.gz") for case_id in val_idx])]
    logging.info(f"val files {len(val_files)}, lr {len(train_files)}")
     # create BasicUNet, DiceLoss and Adam optimizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = get_net().to(device)
    opt= torch.optim.Adam(net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda=lambda epoch: (1 - epoch / max_epochs) ** 0.9)
    logging.info(f"batch size {batch_size}")
    train_transforms = get_xforms("train", keys)
    train_ds = monai.data.CacheDataset(
        data=train_files, transform=train_transforms, cache_rate=0.1, num_workers=6)
    train_loader = monai.data.DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=6,
        pin_memory=torch.cuda.is_available(),
    )
    # create a validation data loader
    val_transforms = get_xforms("val", keys)
    val_ds = monai.data.CacheDataset(
        data=val_files, transform=val_transforms, cache_rate=0.1, num_workers=6)
    val_loader = monai.data.DataLoader(
        val_ds,
        batch_size=1,  # image-level batch to the sliding window method, not the window-level batch
        num_workers=6,
        pin_memory=torch.cuda.is_available(),
    )


    # create evaluator (to be used to measure model quality during training
    val_post_transform = monai.transforms.Compose(
        [AsDiscreted(keys=("pred", "label"), argmax=(True, False), to_onehot=True, n_classes=4)]
    )
    val_handlers = [
        ProgressBar(),
        TensorBoardStatsHandler(log_dir="./runs/", output_transform=lambda x: None),
        CheckpointSaver(save_dir=model_folder, save_dict={"net": net}, save_key_metric=True, key_metric_n_saved=8,save_final=True, final_filename="val_final_model.pt"),
    ]

    evaluator = monai.engines.SupervisedEvaluator(
        device=device,
        val_data_loader=val_loader,
        network=net,
        inferer=get_inferer(),
        post_transform=val_post_transform,
        key_val_metric={
            "val_mean_dice": MeanDice(include_background=False, output_transform=lambda x: (x["pred"], x["label"]))
        },
        val_handlers=val_handlers,
        amp=amp,
    )
    # evaluator as an event handler of the trainer
    train_handlers = [
        #CheckpointLoader(load_path="./runs/val_final_model.pt", load_dict={"net": net}),
        LrScheduleHandler(lr_scheduler=scheduler, print_lr=True),
        ValidationHandler(validator=evaluator, interval=4, epoch_level=True),
        StatsHandler(tag_name="train_loss", output_transform=lambda x: x["loss"]),
        TensorBoardStatsHandler(log_dir="./runs/", tag_name="train_loss", output_transform=lambda x: x["loss"]),
    ]

    trainer = monai.engines.SupervisedTrainer(
        device=device,
        max_epochs=max_epochs,
        train_data_loader=train_loader,
        network=net,
        optimizer=opt,
        loss_function=DiceLoss(to_onehot_y=True, softmax=True),
        inferer=get_inferer(),
        key_train_metric=None,
        train_handlers=train_handlers,
        amp=amp,
    )
    trainer.run()
    


def infer(data_folder=".", model_folder="runs", prediction_folder="output"):
    """
    run inference, the output folder will be "./output"
    """
    raw_dir = os.path.join(prediction_folder,"raw")
    ground_dir = os.path.join(prediction_folder,"ground")
    pred_dir = os.path.join(prediction_folder,"pred")
    dirs = [raw_dir,ground_dir,pred_dir ]
    for dir in dirs:
        if not os.path.exists(dir):
            os.makedirs(dir)

    ckpts = sorted(glob.glob(os.path.join(model_folder, "*.pt")))
    ckpt = ckpts[-3]
    for x in ckpts:
        logging.info(f"available model file: {x}.")
    logging.info("----")
    logging.info(f"using {ckpt}.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = get_net().to(device)
    net.load_state_dict(torch.load(ckpt, map_location=device))
    net.eval()

    images = sorted(glob.glob(os.path.join(
        data_folder, "imagesTr", "*_0000.nii.gz")))
    logging.info(f"infer: image ({len(images)}) folder: {data_folder}")

    keys = ["image", "label"]
    infer_files = [{keys[0]: img, keys[1]: seg} for img, seg in zip(
        [os.path.join(data_folder, "imagesTr", case_id+"_0000.nii.gz") for case_id in val_idx], [os.path.join(data_folder, "labelsTr", case_id+".nii.gz") for case_id in val_idx])]
    
    
    infer_transforms = get_xforms("infer", keys)
    infer_ds = monai.data.Dataset(data=infer_files, transform=infer_transforms)
    infer_loader = monai.data.DataLoader(
        infer_ds,
        batch_size=1,  # image-level batch to the sliding window method, not the window-level batch
        num_workers=6,
        pin_memory=torch.cuda.is_available(),
    )
    inferer = get_inferer()
    saver = monai.data.NiftiSaver(output_dir=prediction_folder, mode="nearest")

    with torch.no_grad():
        for infer_data in infer_loader:
            logging.info(
                f"segmenting {infer_data['image_meta_dict']['filename_or_obj']}")

            infer_ouput = inferer(infer_data[keys[0]].to(device), net)
            raw=infer_data["image_meta_dict"]['filename_or_obj'][0].split(".nii.gz",1)[0].split("/")[-1]
            ground = raw+'_G'
            pred= raw+'_T'

            saver.save_batch(infer_data['image'],infer_data["image_meta_dict"])

            infer_data["image_meta_dict"]['filename_or_obj'][0] = ground+".nii.gz"
            saver.save_batch(infer_data['label'],infer_data["image_meta_dict"])

            infer_ouput = (infer_ouput.argmax(dim=1, keepdims=True)).float()
            infer_data["image_meta_dict"]['filename_or_obj'][0] = pred+".nii.gz"
            saver.save_batch(infer_ouput, infer_data["image_meta_dict"])

            names = [raw,ground,pred]

            for source,dest in zip(names,dirs):
                nifti = glob.glob(os.path.join(prediction_folder,source, "*.nii.gz"))
                shutil.copy2(nifti[0],dest)
                shutil.rmtree(os.path.join(prediction_folder,source))


if __name__ == "__main__":
    """
    Usage:
        # run the training pipeline
        python unet.py train --data_folder "COVID-19-20_v2/Train"
        # run the inference pipeline
        python unet.py infer --data_folder "COVID-19-20_v2/Validation"
    """
    parser = argparse.ArgumentParser(
        description="Run a basic UNet segmentation baseline.")
    parser.add_argument(
        "mode", metavar="mode", default="train", choices=("train", "infer"), type=str, help="mode of workflow"
    )
    parser.add_argument("--data_folder", default="",
                        type=str, help="training data folder")
    parser.add_argument("--model_folder", default="runs",
                        type=str, help="model folder")
    parser.add_argument("--prediction_folder", default="output",
                        type=str, help="output folder")
    args = parser.parse_args()

    monai.config.print_config()
    monai.utils.set_determinism(seed=0)
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)

    if args.mode == "train":
        data_folder = args.data_folder
        train(data_folder=data_folder, model_folder=args.model_folder)
    elif args.mode == "infer":
        data_folder = args.data_folder
        infer(data_folder=data_folder, model_folder=args.model_folder,
              prediction_folder=args.prediction_folder)
    else:
        raise ValueError("Unknown mode.")
