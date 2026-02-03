from tkinter import N
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from PIL import Image
from skimage.color import rgb2lab, lab2rgb, rgb2gray, lab2lch, lch2lab
from skimage import io
from skimage.io import imread
from skimage.transform import resize
from skimage import filters


import numpy as np
from math import ceil
from skimage.io import imread
from sklearn.cluster import KMeans
from sklearn.utils import shuffle
import math

import numpy as np
import matplotlib.pyplot as plt

import sys
from textwrap import wrap
from itertools import combinations
import time
import colour

import easyocr
import cv2

from scipy.ndimage.morphology import distance_transform_edt
from skimage.morphology import skeletonize
from skimage.util import view_as_windows
from icecream import ic


def lch2rgb(lch_arr):
    return lab2rgb(lch2lab(lch_arr))


def rgb2lch(rgb_arr):
    return lab2lch(rgb2lab(rgb_arr))


def mask_gen(mask_size, bright_area, Hdark_i, Hbright_i):
    mask = np.full((mask_size, mask_size), Hdark_i)

    bright_center = mask_size // 2
    if bright_area > 1:
        assert bright_area <= (mask_size - 2), "make sure right_area<=(mask_size-2)"
        if bright_area % 2 == 1:  # * odd
            upper = int(bright_center - (bright_area - np.ceil(bright_area / 2)))
            lower = int(bright_center + (bright_area - np.ceil(bright_area / 2)) + 1)
        if bright_area % 2 == 0:
            upper = int(bright_center - bright_area / 2)
            lower = int(bright_center + bright_area / 2)
        mask[upper:lower, upper:lower] = Hbright_i
    else:
        mask[mask_size // 2, mask_size // 2] = Hbright_i

    return mask


def edge_mask_gen(mask_size, bright_area, Hdark_i, Hbright_i):
    mask = np.full((mask_size, mask_size), Hdark_i)
    mask[[0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4], [0, 2, 4, 1, 3, 0, 2, 4, 1, 3, 0, 2, 4]] = Hbright_i
    return mask



def grid_gen(img, mask_size, bright_size, pattern=2):


    Hdark_i = 0
    Hbright_i = 1
    if pattern == 1:
        mask = np.array([[Hdark_i, Hbright_i], [Hbright_i, Hdark_i]])
    if pattern == 2:

        mask = mask_gen(mask_size, bright_size, Hdark_i, Hbright_i)
    if pattern == 3:
        mask = edge_mask_gen(mask_size, bright_size, Hdark_i, Hbright_i)
        plt.imshow(mask, cmap="gray")
        plt.show()
    row_dups = int((np.ceil(img.shape[0] / mask_size)))
    cols_dups = int(np.ceil(img.shape[1] / mask_size))
    mask = np.tile(mask, (row_dups, cols_dups))

    mask = mask[: img.shape[0], : img.shape[1]]
    return mask


def dest_image(img, mask, bg_illum):
    output = np.copy(img)
    row, col = np.where((mask == 0))

    output[row, col] = bg_illum

    return output


def dest_image2(img, mask, fg_area, bg_avg_rgb, similar_contrast):
    output = np.copy(img)
    row, col = np.where((mask == 0))

    output[row, col] = bg_avg_rgb
    if np.max(bg_avg_rgb) >= 1.0:
        bg_illum = rgb2lab(bg_avg_rgb / 255.0)[0]
    else:
        bg_illum = rgb2lab(bg_avg_rgb)[0]


    if np.max(output) >= 1.0:
        lab_output = rgb2lab(output / 255.0)
    else:
        lab_output = rgb2lab(output)
    row, col = np.where(fg_area & (mask == 1))

    assert bg_illum >= np.max(
        lab_output[fg_area][:, 0]
    ), "background illuminance must be brighter than the background's"

    contrast_diff = abs(bg_illum)
    fg_illum = contrast_diff / 100 * similar_contrast
    lab_output[row, col, 0] = fg_illum

    return lab_output


def derive_edge(bg_image, image):
    assert len(image.shape) == 3, "the image must have three dimensions"
    assert np.max(image) > 100, "the image must be RGB format"
    tgt_img = np.mean(image, axis=2)
    thresh = filters.threshold_sauvola(tgt_img)
    edges = tgt_img < thresh
    filtered_edges = bg_image * edges
    return filtered_edges


def segment_bg(image):
    assert len(image.shape) == 3, "the image must have three dimensions"
    assert np.max(image) > 100, "the image must be RGB format"
    tgt_img = np.mean(image, axis=2)
    threshold = filters.threshold_li(tgt_img)
    fg = tgt_img < threshold
    bg = tgt_img >= threshold
    return bg, fg


def dest_edges(img, mask, edges, bg_illum):
    output = np.copy(img)
    row, col = np.where((mask == 0) * edges)

    output[row, col] = bg_illum
    return output


def get_contours(fg_area):
    return cv2.findContours(fg_area.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)


def test_dest_edges(img, edges, bg_illum):
    output = np.copy(img)
    row, col = np.where(edges == 0)
    output[row, col] = bg_illum
    return output


def dest_contours(fg_area, contours, interval):
    contours_np = np.vstack(contours)
    length = contours_np.shape[0]
    a = np.zeros(fg_area.shape)
    b = np.zeros(fg_area.shape).astype(np.uint8)

    cv2.drawContours(a, contours_np[np.arange(0, length, interval), ::], -1, 1, 1)
    cv2.drawContours(b, contours_np, -1, 1, 1)
    return a, b


def text_ocr(image):
    reader = easyocr.Reader(["en"])
    image = cv2.blur(image, (3, 3))
    result = reader.readtext(image, text_threshold=0.5, low_text=0.3)
    bbox = [i[0] for i in result]
    texts = [i[1] for i in result]
    return bbox, texts


def text_mask_gen(img, cell_size, text_width):
    Hdark_i = 0
    Hbright_i = 1

    mask_area = 3
    mask = np.array([Hdark_i] * (mask_area * mask_area)).reshape((mask_area, mask_area))
    if text_width <= 2:

        mask[[0, 2], [0, 2]] = Hbright_i

    else:
        mask[[1], [1]] = Hbright_i

    mask = np.tile(mask, (img.shape[0] // cell_size, img.shape[1] // cell_size))
    a = np.repeat(mask, cell_size, axis=0)
    b = np.repeat(a, cell_size, axis=1)
    mask = b[: img.shape[0], : img.shape[1]]
    return mask


def dest_text(img, mask, bg_color, fg_color, fg_area):
    bg_illum = bg_color[0]
    fg_illum = fg_color[0]
    TEXT_PLUS = 5
    text_illum = (bg_illum + fg_illum) / 2 + TEXT_PLUS
    text_color = np.array([text_illum, fg_color[1], fg_color[2]])
    output = np.copy(img)
    output[np.where(mask == 0)] = bg_color
    output[np.where(fg_area * (mask == 1))] = text_color
    return output


def dest_text2(img, mask, bg_color, fg_color):
    output = np.copy(img)
    output[np.where(mask == 0)] = bg_color
    return output


def stroke_width(text_fg):
    padded_img = np.pad(text_fg, 2)
    distances = distance_transform_edt(padded_img)
    skeleton = skeletonize(padded_img)
    center_pixel_distances = distances[skeleton]
    stroke_width = np.mean(center_pixel_distances) * 2
    return stroke_width, skeleton


def radial_profile(data, center, isRA=True):
    y, x = np.indices((data.shape))
    r = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
    r = r.astype(np.int64)
    tbin = np.bincount(r.ravel(), data.ravel())
    nr = np.bincount(r.ravel())

    radialprofile = tbin
    return radialprofile, r


def ppc2cpd(pixel_size, distance, ppc):
    return np.pi / (360 * np.arctan(pixel_size / (2 * distance) * ppc))


def dest_contour(image, contour, radius):
    output = np.copy(image)
    contours_np = np.concatenate([i.reshape(-1, 2) for i in contour])
    tgt_list = []
    for contour_pt in contours_np:
        row = contour_pt[1]
        col = contour_pt[0]
        if output[row, col] == 0:
            continue
        min_row = row - radius
        max_row = row + radius + 1
        min_col = col - radius
        max_col = col + radius + 1
        if min_row < 0 or max_row > image.shape[0] or min_col < 0 or max_col > image.shape[1]:
            print("out of limitation")
            continue

        mask_size = 2 * radius + 1
        if mask_size == 1:
            return image

        temp = np.copy(image[min_row:max_row, min_col:max_col])
        if mask_size != 3:
            temp[:mask_size:2, 1:mask_size:2] = 0
            temp[1:mask_size:2, :] = 0

            mask_arr = np.zeros((mask_size, mask_size))
            mask_arr[radius - 2 : radius + 3, radius - 2 : radius + 3] = 1

        else:
            temp[:mask_size:2, 1:mask_size:2] = 0
            temp[1:mask_size:2, :mask_size:2] = 0
            mask_arr = np.ones((mask_size, mask_size))

        temp = temp * mask_arr
        r, c = np.where(temp == 1)
        offsets = np.vstack((r - radius, c - radius)).T
        bright_index_arr = offsets + np.array([row, col])

        output[min_row:max_row, min_col:max_col][:mask_size:2, 1:mask_size:2] = 0
        output[min_row:max_row, min_col:max_col][1:mask_size:2, :] = 0
        output[min_row:max_row, min_col:max_col] = output[min_row:max_row, min_col:max_col] * mask_arr

        tgt_list += bright_index_arr.tolist()
    for arr in tgt_list:

        row = arr[0]
        col = arr[1]

        output[row, col] = 1
    return output


def run_ocr_in_chart(image, output, bg_avg_lab, bboxes):

    if not bboxes:
        bboxes, texts = text_ocr(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

    for bbox in bboxes:
        tl, tr, br, bl = bbox
        tl = (int(tl[0]), int(tl[1]))
        tr = (int(tr[0]), int(tr[1]))
        br = (int(br[0]), int(br[1]))
        bl = (int(bl[0]), int(bl[1]))

        text_region = image[tl[1] : br[1], tl[0] : br[0]]
        text_thresh = filters.threshold_li(rgb2gray(text_region))
        text_fg = rgb2gray(text_region) < text_thresh
        _, fg_area = segment_bg(text_region)
        fg_avg_lab = np.mean(rgb2lab(text_region[fg_area]), axis=0)

        radius = int(np.min(text_region.shape[:2]) / 10)
        if radius >= 5:
            radius = 4
        text_fg_pad = np.pad(text_fg, radius)
        fg_area_pad = np.pad(fg_area, radius)
        text_width, skeleton = stroke_width(fg_area_pad)

        skeleton = skeleton[2:-2, 2:-2]

        row, col = np.where(skeleton == True)
        skeleton_cont = np.vstack((col, row)).T
        result = dest_contour(text_fg_pad, skeleton_cont, radius)[radius:-radius, radius:-radius]
        text_output = dest_text2(rgb2lab(text_region), result, bg_avg_lab, fg_avg_lab)

        output[tl[1] : br[1], tl[0] : br[0]] = (lab2rgb(text_output) * 255).astype(np.uint8)

    return output, bboxes


def disp_visibility(image, pixel_width, distance, mask_area, bright_size, luminance_contrast):
    tgt_img = image[..., 0]
    ft1 = np.fft.fft2(tgt_img)
    ft = np.fft.fftshift(ft1)
    X = tgt_img.shape[1] // 2
    Y = tgt_img.shape[0] // 2
    center = [X, Y]

    disp_contrasts = colour.contrast_sensitivity_function(u=np.arange(0.1, 61, 0.1))

    vis_screen_size = 9.76
    pixel_number = math.sqrt(2 * pixel_width * pixel_width)
    pixel_size = vis_screen_size / pixel_number

    amplitude, r = radial_profile(abs(ft), center)
    cpi = np.unique(r)
    diag_size = np.sqrt((tgt_img.shape[0] / 2) ** 2 + (tgt_img.shape[1] / 2) ** 2)

    sp_ppc = diag_size / cpi
    sp_cpd = ppc2cpd(pixel_size, distance, sp_ppc)


    sp_contrast = amplitude[1:] / amplitude[0]
    sp_vis = sp_contrast >= 1 / (colour.contrast_sensitivity_function(u=sp_cpd[1:]))
    result = sp_contrast[sp_vis]
    amplitude_seen = np.sum(result) / np.sum(sp_contrast) * 100
    num_seen = np.sum(sp_vis) / len(sp_vis) * 100

    return amplitude_seen, num_seen


def generate_privacy_area_img(image, mask_area, contrast_sim, bright_cell):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pixel_width = np.max(image.shape)
    tgt_img = rgb2gray(image)
    img_blur = tgt_img


    thresh2 = filters.threshold_li(tgt_img)
    bg = img_blur >= thresh2
    fg2 = img_blur < thresh2

    bg_area, fg_area = segment_bg(image)

    bg_avg_lab = np.mean(rgb2lab(image[bg_area]), axis=0)
    bg_avg_rgb = np.mean(image[bg_area], axis=0)

    fg_avg_lab = np.mean(rgb2lab(image[fg_area]), axis=0)
    fg_avg_rgb = np.mean(image[fg_area], axis=0)

    mask = grid_gen(image, mask_area, bright_cell, pattern=2)
    output = dest_image2(image, mask, fg2, bg_avg_rgb, contrast_sim)
    output = (lab2rgb(output) * 255.0).astype(np.uint8)
    return output, pixel_width
