import os
import shutil
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2
import pandas as pd
import seaborn as sns
import numpy as np
import albumentations as A
import yaml
import torch
import optuna
from ultralytics import YOLO
from torch.utils.data import Dataset


def organize_kaggle_data(source_path, image_dir, text_dir):
  count = 0
  for root, dirs, files in os.walk(source_path):
    for file in files:
      file_path = os.path.join(root, file)
      if file.lower().endswith('.txt'):
        if os.path.getsize(file_path) == 0: #Sort missing text files along with image file
          continue
        base_name = os.path.splitext(file)[0]
        image_name = str(base_name) + '.jpg'
        image_path = os.path.join(root, image_name)
        if os.path.exists(image_path):
          shutil.copy(file_path, os.path.join(text_dir, file))
          shutil.copy(os.path.join(root, image_name), os.path.join(image_dir, image_name))
          count += 1
  return count

def plot_bounding_boxes(img_dir, txt_dir):
  # each line in text file: (class_id, x_normalized, y_normalized, width_normalized, height_normalized)
  images = sorted(os.listdir(img_dir))
  texts = sorted(os.listdir(txt_dir))
  mix_dirs = list(zip(images, texts))
  fig, axes = plt.subplots(2, 3, figsize = (18, 10))
  axes = axes.flatten()
  for i, (img_filename, txt_filename) in enumerate(mix_dirs):
    img = cv2.imread(os.path.join(img_dir, img_filename))
    img_h, img_w, channel = img.shape
    txt_filepath = os.path.join(txt_dir, txt_filename)
    with open (txt_filepath, 'r', encoding='utf-8') as file:
      boxes_for_image = []
      for line in file:
        class_id, x_N, y_N, w_N, h_N = [float(item) for item in line.strip().split()]
        boxes_for_image.append((class_id, x_N, y_N, w_N, h_N))

    # Draw all bounding boxes on the image
    for class_id, x_N, y_N, w_N, h_N in boxes_for_image:
      center_x = x_N * img_w
      center_y = y_N * img_h
      box_w = w_N * img_w
      box_h = h_N * img_h
      top_left_x = int(center_x - box_w/2)
      top_left_y = int(center_y - box_h/2)
      bottom_right_x = int(center_x + box_w/2)
      bottom_right_y = int(center_y + box_h/2)
      cv2.rectangle(img, (top_left_x, top_left_y), (bottom_right_x, bottom_right_y), (0, 255, 0), 2)
    axes[i].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[i].set_title(f'{img_filename}')
  fig.tight_layout(pad = 3.0)
  plt.show()

label_map = {0: 'car', 1: 'cycle', 2: 'bus', 3: 'truck', 4: 'van'}
def describe_class_distribution(txt_dir, label_map):
  texts = sorted(os.listdir(txt_dir))
  vehicle_distribution = []
  txt_filenames = []
  for i, txt_filename in enumerate(texts):
    txt_filepath = os.path.join(txt_dir, txt_filename)
    df = pd.read_csv(txt_filepath, sep = ' ', header = None) #df[0] is the class_id column
    counts = df[0].value_counts()
    counts_sorted = dict(counts.sort_index(ascending=True)) #class_id sort
    # print(counts_sorted)
    vehicle_distribution.append(counts_sorted)
    txt_filenames.append(txt_filename.split('_original')[0])
  df = pd.DataFrame(vehicle_distribution)
  df.rename(columns=label_map, inplace=True)
  df.fillna(0, inplace=True)
  df = df.astype(int)
  df.index = txt_filenames
  return df

def array2list(Y_array, Y_list):
  for txt_file in Y_array:
    # Lấy tên file từ mảng (X_train đang có dạng [[name1], [name2]])
    Y_list.append(txt_file[0])
    Y_list = [str(name) for name in Y_list]
  return Y_list

def txt2jpg(txt_list, jpg_list):
  for txt_file in txt_list:
    jpg_file = str(txt_file.split('.')[0]) + '.jpg'
    jpg_list.append(jpg_file)

def plot_distribution(labels_dir_list):
  fig, axes = plt.subplots(1,3, figsize=(20, 6))
  ax = [[], [], []]
  for i, labels_dir in enumerate(labels_dir_list):
    df = describe_class_distribution(labels_dir, label_map)
    sum_series = df.sum()
    plot_df = sum_series.reset_index()
    plot_df.columns = ['class', 'count']
    sns.barplot(data=plot_df, x='class', y='count', palette='viridis', ax=axes[i]) #ax=axes[i]: vẽ vào ô thứ i
    for container in axes[i].containers:
      axes[i].bar_label(container, fmt= np.int16, padding=3) #add "count" values on the top of bars
    axes[i].set_yscale('log') # Because of imbalanced class distribution, use "log" function to show data more visually
    axes[i].set_title(f'Imbalanced class distribution in {(labels_dir).split('/data/')[1]} data')
  plt.tight_layout()
  plt.show()

def plot_heatmap(txt_dir):
    img_w = 1920
    img_h = 1080
    texts = sorted(os.listdir(txt_dir))
    x_coordinates = []
    y_coordinates = []
    for txt_filename in texts:
        txt_filepath = os.path.join(txt_dir, txt_filename)
        with open (txt_filepath, 'r', encoding='utf-8') as file:
            for line in file.readlines():
                class_id, x_N, y_N, w_N, h_N = [float(item) for item in line.strip().split()]
                center_x = x_N * img_w
                center_y = y_N * img_h
                x_coordinates.append(center_x)
                y_coordinates.append(center_y)
    plt.figure()
    #use "kdeplot" to plot smooth heatmap
    sns.kdeplot(
        x = x_coordinates, y = y_coordinates,
        fill=True,
        thresh=0,
        levels=100,
        cmap="magma",
        alpha=0.8,
        cbar=True) #add color bar
    plt.xlim(0, img_w)
    plt.ylim(img_h, 0) #reverse the axis y as the same with axes of plotted images
    plt.title(f'Heatmap of vehicle position density(total: {len(x_coordinates)} vehicles)', pad = 30)
    plt.xlabel('pixels')
    plt.ylabel('pixels')
    plt.tight_layout()
    plt.show()

#tạo train/val/test theo chuẩn yolo dataset
class RoundaboutDataset(Dataset):
  def __init__(self, img_dir, label_dir, transform=None):
    self.img_dir = img_dir
    self.label_dir = label_dir
    self.transform = transform
    self.img_files = [f for f in os.listdir(img_dir)]
  def __len__(self):
    return len(self.img_files)
  def __getitem__(self, i):
    img_name = self.img_files[i]
    img_path = os.path.join(self.img_dir, img_name)
    label_name = img_name.replace('.jpg', '.txt')
    label_path = os.path.join(self.label_dir, label_name)
    bboxes = []
    class_ids = []
    # Load image before processing labels
    image = cv2.imread(img_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    with open(label_path, 'r') as f:
      for line in f.readlines():
        data = list(map(float, line.strip().split()))
        class_ids.append(data[0])
        bboxes.append(data[1:])
    if self.transform: #khi transform khác None (tức là biến transform được truyền vào khi gọi class)
      augmented = self.transform(image=image, bboxes=bboxes, class_labels=class_ids)
      image = augmented['image']
      bboxes = augmented['bboxes']
      class_ids = augmented['class_labels']
    return image, torch.tensor(bboxes), torch.tensor(class_ids)
  
def visualize_sample(dataset, idx=0):
    image, bboxes, labels = dataset[idx]

    # Nếu image là Tensor (C, H, W) từ ToTensorV2, chuyển về (H, W, C) để vẽ
    if torch.is_tensor(image):
        image = image.permute(1, 2, 0).cpu().numpy()

        # Nếu đã Normalize (ImageNet), ảnh sẽ khó nhìn, ta đưa về 0-1 để hiển thị
        # Đây là bước đảo ngược tạm thời để xem ảnh rõ hơn
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = std * image + mean
        image = np.clip(image, 0, 1)

    fig, ax = plt.subplots(1, figsize=(8, 8))
    ax.imshow(image)

    height, width, _ = image.shape

    for i, bbox in enumerate(bboxes):
        # YOLO format (x_center, y_center, w, h) chuẩn hóa 0-1
        x_c, y_c, w, h = bbox

        # Chuyển về tọa độ pixel để vẽ (Góc trên bên trái x, y)
        x = (x_c - w/2) * width
        y = (y_c - h/2) * height
        w_px = w * width
        h_px = h * height

        # Vẽ khung hình chữ nhật
        rect = patches.Rectangle((x, y), w_px, h_px, linewidth=2, edgecolor='r', facecolor='none')
        ax.add_patch(rect)

        # Thêm text nhãn
        ax.text(x, y-5, f"Class: {int(labels[i])}", color='white', fontsize=12, bbox=dict(facecolor='red', alpha=0.5))

    plt.title(f"Sample {idx} - Roundabout Check")
    plt.axis('off')
    plt.show()

model = 'yolo11s.pt' #small yolo11 version
def objective(trial):
  model = 'yolo11s.pt' #small yolo11 version
  #tunning these hyperparameters
  lr0 = trial.suggest_float('lr0', 1e-5, 1e-2, log = True)
  momentum = trial.suggest_float('momentum', 0.7, 0.98)
  optimizer = trial.suggest_categorical('optimizer', ['AdamW', 'SGD'])
  #tunning augmentation parameters
  mosaic = trial.suggest_float('mosaic', 0.0, 1.0)
  scale = trial.suggest_float('scale', 0.0, 0.7)
  mixup = trial.suggest_float('mixup', 0.0, 0.5)

  model = YOLO(model)
  
  #trial training
  results = model.train(
    data = '/content/drive/MyDrive/IT/CYBERSOFT_MachineDeeplearning/BTTH-Buổi-24/dataset/roundabout.yaml',
    epochs = 5,
    imgsz = 480,
    lr0 = lr0,
    momentum = momentum,
    optimizer = optimizer, 
    mosaic = mosaic,
    scale = scale,
    mixup = mixup,
    device = 0, #cuda
    batch=32, 
    exist_ok = True, 
    plots = False,    #tắt vẽ biểu đồ trong lúc trial để tuning nhanh hơn
    verbose = False
  )
  return results.fitness #Fitness = 0.1 * mAP50 + 0.9 * mAP50-95 --> cân bằng giữa độ chính xác thô và độ chính xác về vị trí.