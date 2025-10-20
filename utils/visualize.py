import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from einops import rearrange, repeat, reduce




def interpolate4d(tensor4d, size):
    bsz, h1, w1, h2, w2 = tensor4d.size()
    tensor4d = tensor4d.view(bsz, h1, w1, -1).permute(0, 3, 1, 2)
    tensor4d = F.interpolate(tensor4d, size, mode="bilinear", align_corners=True)
    tensor4d = tensor4d.view(bsz, h2, w2, -1).permute(0, 3, 1, 2)
    tensor4d = F.interpolate(tensor4d, size, mode="bilinear", align_corners=True)
    tensor4d = tensor4d.view(bsz, size[0], size[0], size[0], size[0])
    return tensor4d

# Function to draw keypoints
def draw_keypoints(img, keypoints, color=(255, 0, 0)):
    for (x, y) in keypoints:
        cv2.circle(img, (int(x), int(y)), 5, color, -1)

# Function to draw keypoints and lines connecting them
def draw_keypoints_and_lines(img, keypoints1, keypoints2, threshold, color1=(0, 255, 0), color2=(0, 0, 255)):
    for (x1, y1), (x2, y2) in zip(keypoints1, keypoints2):
        distance = np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
        # cv2.circle(img, (int(x1), int(y1)), 5, color1, -1)
        cv2.circle(img, (int(x2), int(y2)), 5, (0, 255, 0) if distance < threshold else (255, 0, 0), -1)
        line_color = (0, 255, 0) if distance < threshold else (255, 0, 0)
        cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), line_color, 2)

# Function to connect keypoints across two images
def connect_keypoints_across_images(img1, img2, keypoints1, keypoints2, img_offset, color=(255, 255, 255)):
    for (x1, y1), (x2, y2) in zip(keypoints1, keypoints2):
        cv2.line(img1, (int(x1), int(y1)), (int(x2) + img_offset, int(y2)), color, 2)
        cv2.line(img2, (int(x2), int(y2)), (int(x1) - img_offset, int(y1)), color, 2)

# Function to unnormalize images
def unnormalize_image(img, mean, std):
    mean = np.array(mean).reshape(3,1,1)
    std = np.array(std).reshape(3,1,1)
    img = img * std + mean
    img = np.transpose(img, (1,2,0))
    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    return img

def output_qualitative_results(src_img, trg_img, src_kps, trg_kps, prd_trg_kps, n_pts, output_path):
    # Convert tensors to numpy arrays
    src_keypoints = src_kps[:,:n_pts].t().detach().cpu().numpy()
    trg_keypoints = trg_kps[:,:n_pts].t().detach().cpu().numpy()
    predicted_trg_keypoints = prd_trg_kps[:,:n_pts].t().detach().cpu().numpy()

    # Mean and std used for normalization
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    # Unnormalize images
    src_img = unnormalize_image(src_img.cpu().numpy(), mean, std)
    trg_img = unnormalize_image(trg_img.cpu().numpy(), mean, std)


    # Create copies of images for drawing
    src_img_kp = src_img.copy()
    trg_img_kp = trg_img.copy()
    trg_img_kp_pred = trg_img.copy()

    # Draw keypoints on images
    draw_keypoints(src_img_kp, src_keypoints, color=(0, 0, 255))  # Red circles
    draw_keypoints(trg_img_kp, trg_keypoints, color=(0, 0, 255))  # Green circles
    draw_keypoints_and_lines(trg_img_kp_pred, trg_keypoints, predicted_trg_keypoints, threshold=15, color1=(0, 0, 255), color2=(0, 255, 0))  # Green and Red with lines

    # Connect keypoints across the first two images
    connect_keypoints_across_images(src_img_kp, trg_img_kp, src_keypoints, trg_keypoints, img_offset=src_img.shape[1])

    # Concatenate images horizontally
    concatenated_img = np.concatenate((src_img_kp, trg_img_kp, trg_img_kp_pred), axis=1)

    # Save the concatenated image
    cv2.imwrite("visualizations/ours_fail/{}.png".format(output_path), cv2.cvtColor(concatenated_img, cv2.COLOR_RGB2BGR))

    print(f"Result saved as {output_path}")

def output_mamba_visualizations(src_img, trg_img, src_kps, trg_kps, n_pts, corr_tensor1, corr_tensor2, corr_tensor3, batch_idx):

    # Mean and std used for normalization
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    # Unnormalize images
    src_img = unnormalize_image(src_img.cpu().numpy(), mean, std)
    trg_img = unnormalize_image(trg_img.cpu().numpy(), mean, std)
    
    src_img = cv2.resize(src_img, (224, 224))
    trg_img = cv2.resize(trg_img, (224, 224))

    src_kps = src_kps[:,:n_pts].t().detach().cpu().numpy() * (224/420)
    trg_kps = trg_kps[:,:n_pts].t().detach().cpu().numpy() * (224/420)

    src_kps = src_kps.astype(int)
    trg_kps = trg_kps.astype(int)
    
    corr_tensor1 = corr_tensor1[..., 0]
    corr_tensor2 = corr_tensor2[..., 0]

    corr_tensor1 = rearrange(corr_tensor1, '1 (h1 w1 h2 w2) -> 1 h1 w1 h2 w2', h1=30, w1=30, h2=30, w2=30)
    corr_tensor2 = rearrange(corr_tensor2, '1 (h1 w1 h2 w2) -> 1 h1 w1 h2 w2', h1=30, w1=30, h2=30, w2=30)
    corr_tensor3 = rearrange(corr_tensor3, '1 (h1 w1)(h2 w2)-> 1 h1 w1 h2 w2', h1=30, w1=30, h2=30, w2=30)

    corr_tensor1 = interpolate4d(corr_tensor1, (224,224))[0].float().cpu().numpy()
    corr_tensor2 = interpolate4d(corr_tensor2, (224,224))[0].float().cpu().numpy()
    corr_tensor3 = interpolate4d(corr_tensor3, (224,224))[0].float().cpu().numpy()

    for i in range(n_pts):
        fig, axs = plt.subplots(1, 5, figsize=(20, 4))

        # Plot src image with keypoints
        axs[0].imshow(src_img)
        axs[0].scatter(src_kps[i][0], src_kps[i][1], color='red', s=30)

        # Plot trg image with keypoints
        axs[1].imshow(trg_img)
        # You'll need to specify corresponding keypoints on the target image (trg_x, trg_y)
        axs[1].scatter(trg_kps[i][0], trg_kps[i][1], color='red', s=30)  # Add other points similarly

        # Function to extract and overlay correlation map as heatmap
        def plot_corr_overlay(ax, tensor, kp_idx, trg_img):
            x, y = src_kps[i]
            corr_map = tensor[x, y, :, :]  # Assuming the tensor matches (x, y) indexing
            ax.imshow(trg_img)
            ax.imshow(corr_map, cmap='viridis', alpha=0.6)  # Adjust alpha for transparency
            ax.scatter(trg_kps[i][0], trg_kps[i][1], color='white', s=30)  # Highlight the keypoint
            # ax.set_title(f'Overlay Map for Keypoint {kp_idx + 1}')

        # Overlay correlation maps
        plot_corr_overlay(axs[2], corr_tensor1, 0, trg_img)
        plot_corr_overlay(axs[3], corr_tensor2, 1, trg_img)
        plot_corr_overlay(axs[4], corr_tensor3, 2, trg_img)

        for ax in axs:
            ax.axis('off')  # Turn off axis

        # Save the figure
        plt.savefig('correlation_viz_other/{}_{}.png'.format(batch_idx, i), bbox_inches='tight', dpi=300)
        plt.close(fig)  # Close the figure to free memory